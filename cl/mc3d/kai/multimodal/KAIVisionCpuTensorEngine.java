package cl.mc3d.kai.multimodal;

import cl.mc3d.kai.llama.KAICudaQ4KRuntime;
import java.util.Arrays;
import java.util.Locale;
import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.ForkJoinWorkerThread;
import java.util.function.IntConsumer;
import java.util.stream.IntStream;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

/**
 * V6.32.0 hybrid tensor backend (CPU authority + gated CUDA GEMM) for vision reference/failover.
 *
 * <p>The design intentionally mirrors llama.cpp/ggml execution at a primitive
 * level: matrix multiplication, row softmax and matrix-style attention are
 * separate operations.  The CPU implementation remains the numerical and
 * functional authority for future GPU promotion.</p>
 */
public final class KAIVisionCpuTensorEngine {
    private static final VectorSpecies<Float> F32 = FloatVector.SPECIES_PREFERRED;
    private static final int DEFAULT_THREADS = Math.max(1,
            Math.min(12, Math.max(1, Runtime.getRuntime().availableProcessors() - 2)));
    private static final int THREADS = Math.max(1, Integer.getInteger("kai.vision.cpu.threads", DEFAULT_THREADS));
    private static final ForkJoinPool POOL = new ForkJoinPool(
            THREADS,
            pool -> {
                ForkJoinWorkerThread t = ForkJoinPool.defaultForkJoinWorkerThreadFactory.newThread(pool);
                t.setDaemon(true);
                t.setName("kai-vision-cpu-" + t.getPoolIndex());
                return t;
            },
            null,
            false);

    private static final ThreadLocal<Scratch> SCRATCH = ThreadLocal.withInitial(Scratch::new);

    private KAIVisionCpuTensorEngine() { }

    public static int threads() { return THREADS; }
    public static int vectorLanes() { return F32.length(); }
    public static int vectorBits() { return F32.vectorBitSize(); }

    public static Matrix patchify(KAIImageTensor image, int patchSize) {
        if (image.channels() != 3 || patchSize <= 0
                || image.width() % patchSize != 0 || image.height() % patchSize != 0) {
            throw new IllegalArgumentException("image dimensions must be divisible by patch size");
        }
        float[] src = image.dataInternal();
        int pw = image.width() / patchSize;
        int ph = image.height() / patchSize;
        int patchElements = 3 * patchSize * patchSize;
        float[] out = new float[Math.multiplyExact(pw * ph, patchElements)];
        int plane = image.width() * image.height();
        parallelFor(ph, py -> {
            for (int px = 0; px < pw; px++) {
                int dst = (py * pw + px) * patchElements;
                int k = 0;
                for (int c = 0; c < 3; c++) {
                    for (int y = 0; y < patchSize; y++) {
                        int base = c * plane + (py * patchSize + y) * image.width() + px * patchSize;
                        System.arraycopy(src, base, out, dst + k, patchSize);
                        k += patchSize;
                    }
                }
            }
        });
        return new Matrix(pw * ph, patchElements, out);
    }

    /** activations [M,K], weights row-major [N,K], result [M,N]. */
    public static Matrix gemm(Matrix activations, float[] weights, int out, int in, float[] bias) {
        if (activations == null || activations.cols != in || weights == null
                || out <= 0 || in <= 0 || weights.length != Math.multiplyExact(out, in)
                || (bias != null && bias.length != out)) {
            throw new IllegalArgumentException("invalid GEMM geometry");
        }
        final int m = activations.rows;

        // V6.32.0: promote large vision GEMMs to the already-certified Phoenix
        // CUDA production context. A fresh bounded numerical gate is performed
        // per geometry. Null means unavailable/rejected/failure and preserves
        // this exact Vector-API CPU implementation as permanent fallback.
        long ops = (long) m * out * in;
        long minGpuOps = Math.max(1L, Long.getLong("kai.cuda.vision.gemm.minOps", 1_000_000L));
        if (ops >= minGpuOps) {
            float[] gpu = KAICudaQ4KRuntime.executeVisionF32Gemm(
                    weights, out, in, activations.data, m, bias);
            if (gpu != null) return new Matrix(m, out, gpu);
        }

        final float[] a = activations.data;
        final float[] y = new float[Math.multiplyExact(m, out)];
        final int lanes = F32.length();
        final int upper = F32.loopBound(in);

        parallelFor(m, row -> {
            int aBase = row * in;
            int yBase = row * out;
            for (int r = 0; r < out; r++) {
                int wBase = r * in;
                FloatVector acc = FloatVector.zero(F32);
                int c = 0;
                for (; c < upper; c += lanes) {
                    FloatVector xv = FloatVector.fromArray(F32, a, aBase + c);
                    FloatVector wv = FloatVector.fromArray(F32, weights, wBase + c);
                    acc = xv.fma(wv, acc);
                }
                float sum = acc.reduceLanes(VectorOperators.ADD);
                for (; c < in; c++) sum = Math.fma(a[aBase + c], weights[wBase + c], sum);
                y[yBase + r] = sum + (bias == null ? 0.0f : bias[r]);
            }
        });
        return new Matrix(m, out, y);
    }

    public static Matrix layerNorm(Matrix x, float[] gamma, float[] beta, float eps) {
        if (x == null || gamma == null || x.cols != gamma.length || !(eps > 0.0f)
                || (beta != null && beta.length != gamma.length)) {
            throw new IllegalArgumentException("invalid LayerNorm geometry");
        }
        float[] gpuLayerNorm = KAICudaQ4KRuntime.executeVisionLayerNorm(
                x.data, x.rows, x.cols, gamma, beta, eps);
        if (gpuLayerNorm != null) return new Matrix(x.rows, x.cols, gpuLayerNorm);
        final int n = x.cols;
        final int lanes = F32.length();
        final int upper = F32.loopBound(n);
        float[] out = new float[x.data.length];
        parallelFor(x.rows, r -> {
            int base = r * n;
            FloatVector sumV = FloatVector.zero(F32);
            int i = 0;
            for (; i < upper; i += lanes) {
                sumV = sumV.add(FloatVector.fromArray(F32, x.data, base + i));
            }
            double sum = sumV.reduceLanes(VectorOperators.ADD);
            for (; i < n; i++) sum += x.data[base + i];
            double mean = sum / n;
            FloatVector meanV = FloatVector.broadcast(F32, (float) mean);
            FloatVector varV = FloatVector.zero(F32);
            i = 0;
            for (; i < upper; i += lanes) {
                FloatVector d = FloatVector.fromArray(F32, x.data, base + i).sub(meanV);
                varV = d.fma(d, varV);
            }
            double varSum = varV.reduceLanes(VectorOperators.ADD);
            for (; i < n; i++) {
                double d = x.data[base + i] - mean;
                varSum += d * d;
            }
            float inv = (float) (1.0 / Math.sqrt(varSum / n + eps));
            FloatVector invV = FloatVector.broadcast(F32, inv);
            i = 0;
            for (; i < upper; i += lanes) {
                FloatVector v = FloatVector.fromArray(F32, x.data, base + i);
                FloatVector g = FloatVector.fromArray(F32, gamma, i);
                FloatVector o = v.sub(meanV).mul(invV).mul(g);
                if (beta != null) o = o.add(FloatVector.fromArray(F32, beta, i));
                o.intoArray(out, base + i);
            }
            for (; i < n; i++) {
                float b = beta == null ? 0.0f : beta[i];
                out[base + i] = (x.data[base + i] - (float) mean) * inv * gamma[i] + b;
            }
        });
        return new Matrix(x.rows, x.cols, out);
    }

    public static void geluInPlace(Matrix x) {
        float[] gpuGelu = KAICudaQ4KRuntime.executeVisionGelu(x.data);
        if (gpuGelu != null) {
            System.arraycopy(gpuGelu, 0, x.data, 0, x.data.length);
            return;
        }
        final double k = Math.sqrt(2.0 / Math.PI);
        parallelFor(x.rows, r -> {
            int base = r * x.cols;
            for (int i = 0; i < x.cols; i++) {
                double v = x.data[base + i];
                x.data[base + i] = (float) (0.5 * v * (1.0 + Math.tanh(k * (v + 0.044715 * v * v * v))));
            }
        });
    }

    public static void addInPlace(Matrix dst, Matrix src) {
        requireSame(dst, src, "add");
        float[] gpuAdd = KAICudaQ4KRuntime.executeVisionAdd(dst.data, src.data);
        if (gpuAdd != null) {
            System.arraycopy(gpuAdd, 0, dst.data, 0, dst.data.length);
            return;
        }
        final int lanes = F32.length();
        final int upper = F32.loopBound(dst.data.length);
        int chunks = Math.max(1, dst.data.length / Math.max(1, 64 * 1024));
        parallelFor(chunks, chunk -> {
            int from = (int) ((long) dst.data.length * chunk / chunks);
            int to = (int) ((long) dst.data.length * (chunk + 1) / chunks);
            int i = from;
            int vectorTo = to - ((to - i) % lanes);
            for (; i < vectorTo; i += lanes) {
                FloatVector.fromArray(F32, dst.data, i)
                        .add(FloatVector.fromArray(F32, src.data, i))
                        .intoArray(dst.data, i);
            }
            for (; i < to; i++) dst.data[i] += src.data[i];
        });
    }

    public static void addBiasInPlace(Matrix x, float[] bias) {
        if (x == null || bias == null || x.cols != bias.length) throw new IllegalArgumentException("bias geometry");
        final int lanes = F32.length();
        final int upper = F32.loopBound(x.cols);
        parallelFor(x.rows, r -> {
            int base = r * x.cols;
            int c = 0;
            for (; c < upper; c += lanes) {
                FloatVector.fromArray(F32, x.data, base + c)
                        .add(FloatVector.fromArray(F32, bias, c))
                        .intoArray(x.data, base + c);
            }
            for (; c < x.cols; c++) x.data[base + c] += bias[c];
        });
    }

    public static Matrix qwenSpatialReorder(Matrix x, int gridW, int gridH, int merge) {
        if (merge <= 0 || gridW % merge != 0 || gridH % merge != 0 || x.rows != gridW * gridH) {
            throw new IllegalArgumentException("invalid Qwen spatial reorder grid");
        }
        float[] out = new float[x.data.length];
        int groupsX = gridW / merge;
        int groupsY = gridH / merge;
        parallelFor(groupsY, gyGroup -> {
            int gy = gyGroup * merge;
            for (int gxGroup = 0; gxGroup < groupsX; gxGroup++) {
                int gx = gxGroup * merge;
                int groupBase = (gyGroup * groupsX + gxGroup) * merge * merge;
                int local = 0;
                for (int my = 0; my < merge; my++) {
                    for (int mx = 0; mx < merge; mx++) {
                        int srcRow = (gy + my) * gridW + gx + mx;
                        int dstRow = groupBase + local++;
                        System.arraycopy(x.data, srcRow * x.cols, out, dstRow * x.cols, x.cols);
                    }
                }
            }
        });
        return new Matrix(x.rows, x.cols, out);
    }

    /** Reinterpret consecutive rows as wider rows. No copy. */
    public static Matrix mergeConsecutive(Matrix x, int factor) {
        if (x == null || factor <= 0 || x.rows % factor != 0) throw new IllegalArgumentException("invalid merge factor");
        return new Matrix(x.rows / factor, Math.multiplyExact(x.cols, factor), x.data);
    }

    public static Matrix resizePositionBilinearAlignCorners(Matrix source, int targetW, int targetH) {
        if (source == null || targetW <= 0 || targetH <= 0) throw new IllegalArgumentException("invalid position resize");
        int srcSide = (int) Math.round(Math.sqrt(source.rows));
        if (srcSide * srcSide != source.rows) throw new IllegalArgumentException("position table is not square");
        float[] out = new float[Math.multiplyExact(targetW * targetH, source.cols)];
        parallelFor(targetH, y -> {
            double sy = targetH == 1 ? 0.0 : (double) y * (srcSide - 1) / (targetH - 1);
            int y0 = (int) Math.floor(sy), y1 = Math.min(srcSide - 1, y0 + 1);
            double fy = sy - y0;
            for (int xt = 0; xt < targetW; xt++) {
                double sx = targetW == 1 ? 0.0 : (double) xt * (srcSide - 1) / (targetW - 1);
                int x0 = (int) Math.floor(sx), x1 = Math.min(srcSide - 1, x0 + 1);
                double fx = sx - x0;
                int dst = (y * targetW + xt) * source.cols;
                int p00 = (y0 * srcSide + x0) * source.cols;
                int p01 = (y0 * srcSide + x1) * source.cols;
                int p10 = (y1 * srcSide + x0) * source.cols;
                int p11 = (y1 * srcSide + x1) * source.cols;
                for (int c = 0; c < source.cols; c++) {
                    double top = source.data[p00 + c] + (source.data[p01 + c] - source.data[p00 + c]) * fx;
                    double bot = source.data[p10 + c] + (source.data[p11 + c] - source.data[p10 + c]) * fx;
                    out[dst + c] = (float) (top + (bot - top) * fy);
                }
            }
        });
        return new Matrix(targetW * targetH, source.cols, out);
    }

    public static void qwenVisionMropeFusedQkvInPlace(Matrix qkv, int hidden, int heads,
                                                       int gridW, int gridH, int merge) {
        if (qkv == null || qkv.rows != gridW * gridH || qkv.cols != hidden * 3
                || hidden % heads != 0 || merge <= 0) {
            throw new IllegalArgumentException("invalid fused QKV M-RoPE geometry");
        }
        int dHead = hidden / heads;
        int nDims = dHead / 2;
        if (dHead != nDims * 2 || (nDims & 1) != 0) throw new IllegalArgumentException("unsupported Qwen3-VL head dimension=" + dHead);
        int section = nDims / 2;
        double thetaScale = Math.pow(10000.0, -2.0 / nDims);
        double[] freq = new double[nDims];
        for (int k = 0; k < nDims; k++) freq[k] = Math.pow(thetaScale, k < section ? k : k - section);

        int groupsX = gridW / merge;
        parallelFor(qkv.rows, token -> {
            int group = token / (merge * merge);
            int local = token % (merge * merge);
            int gy = (group / groupsX) * merge;
            int gx = (group % groupsX) * merge;
            int py = gy + local / merge;
            int px = gx + local % merge;
            int row = token * qkv.cols;
            for (int k = 0; k < nDims; k++) {
                int pos = k < section ? py : px;
                double angle = pos * freq[k];
                float cs = (float) Math.cos(angle);
                float sn = (float) Math.sin(angle);
                for (int h = 0; h < heads; h++) {
                    int off = h * dHead;
                    rotatePair(qkv.data, row + off + k, row + off + k + nDims, cs, sn);
                    int kBase = row + hidden;
                    rotatePair(qkv.data, kBase + off + k, kBase + off + k + nDims, cs, sn);
                }
            }
        });
    }

    /**
     * Exact non-flash bidirectional attention over fused [Q|K|V]. Softmax is
     * evaluated once per query/head and its probabilities are reused for P*V.
     */
    public static Matrix attentionFusedQkv(Matrix qkv, int hidden, int heads) {
        if (qkv == null || qkv.cols != hidden * 3 || hidden % heads != 0) {
            throw new IllegalArgumentException("invalid fused attention geometry");
        }
        final int tokens = qkv.rows;
        final int d = hidden / heads;
        final float scale = (float) (1.0 / Math.sqrt(d));
        final int lanes = F32.length();
        final int upper = F32.loopBound(d);
        float[] out = new float[Math.multiplyExact(tokens, hidden)];

        parallelFor(Math.multiplyExact(tokens, heads), task -> {
            int i = task / heads;
            int h = task - i * heads;
            int off = h * d;
            int qBase = i * qkv.cols + off;
            Scratch scratch = SCRATCH.get();
            float[] scores = scratch.scores(tokens);
            float max = -Float.MAX_VALUE;
            for (int j = 0; j < tokens; j++) {
                int kBase = j * qkv.cols + hidden + off;
                FloatVector acc = FloatVector.zero(F32);
                int z = 0;
                for (; z < upper; z += lanes) {
                    FloatVector qv = FloatVector.fromArray(F32, qkv.data, qBase + z);
                    FloatVector kv = FloatVector.fromArray(F32, qkv.data, kBase + z);
                    acc = qv.fma(kv, acc);
                }
                float s = acc.reduceLanes(VectorOperators.ADD);
                for (; z < d; z++) s = Math.fma(qkv.data[qBase + z], qkv.data[kBase + z], s);
                s *= scale;
                scores[j] = s;
                if (s > max) max = s;
            }
            double denom = 0.0;
            for (int j = 0; j < tokens; j++) {
                float p = (float) Math.exp(scores[j] - max);
                scores[j] = p;
                denom += p;
            }
            float inv = (float) (1.0 / denom);
            for (int j = 0; j < tokens; j++) scores[j] *= inv;

            float[] accum = scratch.accum(d);
            Arrays.fill(accum, 0, d, 0.0f);
            for (int j = 0; j < tokens; j++) {
                float p = scores[j];
                int vBase = j * qkv.cols + hidden * 2 + off;
                int z = 0;
                FloatVector pv = FloatVector.broadcast(F32, p);
                for (; z < upper; z += lanes) {
                    FloatVector av = FloatVector.fromArray(F32, accum, z);
                    FloatVector vv = FloatVector.fromArray(F32, qkv.data, vBase + z);
                    vv.fma(pv, av).intoArray(accum, z);
                }
                for (; z < d; z++) accum[z] = Math.fma(p, qkv.data[vBase + z], accum[z]);
            }
            System.arraycopy(accum, 0, out, i * hidden + off, d);
        });
        return new Matrix(tokens, hidden, out);
    }

    public static Matrix concatColumns(Matrix... matrices) {
        if (matrices == null || matrices.length == 0) throw new IllegalArgumentException("no matrices");
        int rows = matrices[0].rows;
        int cols = 0;
        for (Matrix m : matrices) {
            if (m == null || m.rows != rows) throw new IllegalArgumentException("concat row mismatch");
            cols = Math.addExact(cols, m.cols);
        }
        final int totalCols = cols;
        float[] out = new float[Math.multiplyExact(rows, totalCols)];
        parallelFor(rows, r -> {
            int dst = r * totalCols;
            for (Matrix m : matrices) {
                System.arraycopy(m.data, r * m.cols, out, dst, m.cols);
                dst += m.cols;
            }
        });
        return new Matrix(rows, totalCols, out);
    }

    public static float[][] toRows(Matrix x) {
        float[][] out = new float[x.rows][x.cols];
        parallelFor(x.rows, r -> System.arraycopy(x.data, r * x.cols, out[r], 0, x.cols));
        return out;
    }

    public static Matrix fromModelMatrix(KAIMmprojCpuModel.Matrix m) {
        return new Matrix(m.rows(), m.cols(), m.values());
    }

    public static String runtimeDescription() {
        return String.format(Locale.ROOT, "threads=%d vectorBits=%d lanes=%d", THREADS, vectorBits(), vectorLanes());
    }

    private static void requireSame(Matrix a, Matrix b, String op) {
        if (a == null || b == null || a.rows != b.rows || a.cols != b.cols) {
            throw new IllegalArgumentException(op + " geometry mismatch");
        }
    }

    private static void rotatePair(float[] a, int ia, int ib, float cs, float sn) {
        float va = a[ia], vb = a[ib];
        a[ia] = Math.fma(va, cs, -vb * sn);
        a[ib] = Math.fma(va, sn, vb * cs);
    }

    private static void parallelFor(int count, IntConsumer body) {
        if (count <= 0) return;
        if (THREADS <= 1 || count < 4) {
            for (int i = 0; i < count; i++) body.accept(i);
            return;
        }
        POOL.submit(() -> IntStream.range(0, count).parallel().forEach(body)).join();
    }

    public static final class Matrix {
        public final int rows;
        public final int cols;
        public final float[] data;

        public Matrix(int rows, int cols, float[] data) {
            if (rows <= 0 || cols <= 0 || data == null || data.length != Math.multiplyExact(rows, cols)) {
                throw new IllegalArgumentException("invalid matrix " + rows + "x" + cols);
            }
            this.rows = rows;
            this.cols = cols;
            this.data = data;
        }
    }

    private static final class Scratch {
        private float[] scores = new float[0];
        private float[] accum = new float[0];
        float[] scores(int n) {
            if (scores.length < n) scores = new float[n];
            return scores;
        }
        float[] accum(int n) {
            if (accum.length < n) accum = new float[n];
            return accum;
        }
    }
}
