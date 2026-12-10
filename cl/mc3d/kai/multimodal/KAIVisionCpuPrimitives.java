package cl.mc3d.kai.multimodal;

import java.util.Arrays;

/** Deterministic scalar CPU authority for the first KAI vision path. */
public final class KAIVisionCpuPrimitives {
    private KAIVisionCpuPrimitives() { }

    public static float[][] patchify(KAIImageTensor image, int patchSize) {
        if (image.channels() != 3 || patchSize <= 0
                || image.width() % patchSize != 0 || image.height() % patchSize != 0) {
            throw new IllegalArgumentException("image dimensions must be divisible by patch size");
        }
        float[] src = image.dataInternal();
        int pw = image.width() / patchSize;
        int ph = image.height() / patchSize;
        int patchElements = 3 * patchSize * patchSize;
        float[][] out = new float[pw * ph][patchElements];
        int plane = image.width() * image.height();
        int p = 0;
        for (int py = 0; py < ph; py++) {
            for (int px = 0; px < pw; px++) {
                float[] row = out[p++];
                int k = 0;
                // GGML conv input order for [x,y,c]: x fastest, then y, then channel.
                for (int c = 0; c < 3; c++) {
                    for (int y = 0; y < patchSize; y++) {
                        int base = c * plane + (py * patchSize + y) * image.width() + px * patchSize;
                        for (int x = 0; x < patchSize; x++) row[k++] = src[base + x];
                    }
                }
            }
        }
        return out;
    }

    /** weights are [out][in], activations are [tokens][in]. */
    public static float[][] gemm(float[][] activations, float[] weights, int out, int in, float[] bias) {
        if (activations == null || weights == null || out <= 0 || in <= 0
                || weights.length != Math.multiplyExact(out, in)
                || (bias != null && bias.length != out)) {
            throw new IllegalArgumentException("invalid GEMM geometry");
        }
        float[][] result = new float[activations.length][out];
        for (int t = 0; t < activations.length; t++) {
            float[] x = activations[t];
            if (x.length != in) throw new IllegalArgumentException("GEMM input width mismatch");
            float[] y = result[t];
            for (int r = 0; r < out; r++) {
                double sum = bias == null ? 0.0 : bias[r];
                int w = r * in;
                for (int c = 0; c < in; c++) sum += (double) weights[w + c] * x[c];
                y[r] = (float) sum;
            }
        }
        return result;
    }

    public static float[][] layerNorm(float[][] x, float[] gamma, float[] beta, float eps) {
        if (x == null || x.length == 0 || gamma == null || !(eps > 0.0f)) {
            throw new IllegalArgumentException("invalid LayerNorm input");
        }
        int n = gamma.length;
        if (beta != null && beta.length != n) throw new IllegalArgumentException("LayerNorm beta mismatch");
        float[][] out = new float[x.length][n];
        for (int r = 0; r < x.length; r++) {
            if (x[r].length != n) throw new IllegalArgumentException("LayerNorm width mismatch");
            double mean = 0.0;
            for (float v : x[r]) mean += v;
            mean /= n;
            double var = 0.0;
            for (float v : x[r]) { double d = v - mean; var += d * d; }
            var /= n;
            double inv = 1.0 / Math.sqrt(var + eps);
            for (int i = 0; i < n; i++) {
                float b = beta == null ? 0.0f : beta[i];
                out[r][i] = (float) (((x[r][i] - mean) * inv) * gamma[i] + b);
            }
        }
        return out;
    }

    public static void geluInPlace(float[][] x) {
        final double k = Math.sqrt(2.0 / Math.PI);
        for (float[] row : x) for (int i = 0; i < row.length; i++) {
            double v = row[i];
            row[i] = (float) (0.5 * v * (1.0 + Math.tanh(k * (v + 0.044715 * v * v * v))));
        }
    }

    public static void quickGeluInPlace(float[][] x) {
        for (float[] row : x) for (int i = 0; i < row.length; i++) {
            double v = row[i];
            row[i] = (float) (v / (1.0 + Math.exp(-1.702 * v)));
        }
    }

    public static float[][] add(float[][] a, float[][] b) {
        if (a.length != b.length) throw new IllegalArgumentException("matrix row mismatch");
        float[][] out = new float[a.length][];
        for (int r = 0; r < a.length; r++) {
            if (a[r].length != b[r].length) throw new IllegalArgumentException("matrix width mismatch");
            out[r] = new float[a[r].length];
            for (int c = 0; c < a[r].length; c++) out[r][c] = a[r][c] + b[r][c];
        }
        return out;
    }

    public static void addPositionInPlace(float[][] x, float[][] pos) {
        if (x.length != pos.length) throw new IllegalArgumentException("position count mismatch");
        for (int r = 0; r < x.length; r++) {
            if (x[r].length != pos[r].length) throw new IllegalArgumentException("position width mismatch");
            for (int c = 0; c < x[r].length; c++) x[r][c] += pos[r][c];
        }
    }

    /** Full bidirectional MHA, no KV cache. q/k/v are [tokens][hidden]. */
    public static float[][] attention(float[][] q, float[][] k, float[][] v, int heads) {
        int tokens = q.length;
        if (tokens == 0 || k.length != tokens || v.length != tokens) throw new IllegalArgumentException("attention rows");
        int hidden = q[0].length;
        if (hidden % heads != 0) throw new IllegalArgumentException("hidden not divisible by heads");
        int d = hidden / heads;
        float scale = (float) (1.0 / Math.sqrt(d));
        float[][] out = new float[tokens][hidden];
        float[] scores = new float[tokens];
        for (int h = 0; h < heads; h++) {
            int off = h * d;
            for (int i = 0; i < tokens; i++) {
                float max = -Float.MAX_VALUE;
                for (int j = 0; j < tokens; j++) {
                    double s = 0.0;
                    for (int z = 0; z < d; z++) s += (double) q[i][off + z] * k[j][off + z];
                    float fv = (float) (s * scale);
                    scores[j] = fv;
                    if (fv > max) max = fv;
                }
                double denom = 0.0;
                for (int j = 0; j < tokens; j++) denom += Math.exp(scores[j] - max);
                for (int z = 0; z < d; z++) {
                    double sum = 0.0;
                    for (int j = 0; j < tokens; j++) {
                        double p = Math.exp(scores[j] - max) / denom;
                        sum += p * v[j][off + z];
                    }
                    out[i][off + z] = (float) sum;
                }
            }
        }
        return out;
    }

    public static float[][] spatialMerge2x2(float[][] x, int gridW, int gridH) {
        if (gridW <= 0 || gridH <= 0 || (gridW & 1) != 0 || (gridH & 1) != 0
                || x.length != gridW * gridH) throw new IllegalArgumentException("invalid 2x2 merge grid");
        int d = x[0].length;
        float[][] out = new float[(gridW / 2) * (gridH / 2)][d * 4];
        int o = 0;
        for (int y = 0; y < gridH; y += 2) for (int x0 = 0; x0 < gridW; x0 += 2) {
            float[] row = out[o++];
            int p = 0;
            int[] ids = { y * gridW + x0, y * gridW + x0 + 1,
                          (y + 1) * gridW + x0, (y + 1) * gridW + x0 + 1 };
            for (int id : ids) { System.arraycopy(x[id], 0, row, p, d); p += d; }
        }
        return out;
    }

    public static float[][] copy(float[][] x) {
        float[][] out = new float[x.length][];
        for (int i = 0; i < x.length; i++) out[i] = Arrays.copyOf(x[i], x[i].length);
        return out;
    }

    public static float[][] splitColumns(float[][] x, int offset, int width) {
        if (x == null || x.length == 0 || offset < 0 || width <= 0) throw new IllegalArgumentException("invalid column split");
        float[][] out = new float[x.length][width];
        for (int r = 0; r < x.length; r++) {
            if (offset + width > x[r].length) throw new IllegalArgumentException("column split outside row");
            System.arraycopy(x[r], offset, out[r], 0, width);
        }
        return out;
    }

    public static float[][] concatColumns(float[][]... matrices) {
        if (matrices == null || matrices.length == 0) throw new IllegalArgumentException("no matrices to concatenate");
        int rows = matrices[0].length;
        int width = 0;
        for (float[][] m : matrices) {
            if (m == null || m.length != rows) throw new IllegalArgumentException("concat row mismatch");
            if (rows > 0) width = Math.addExact(width, m[0].length);
        }
        float[][] out = new float[rows][width];
        for (int r = 0; r < rows; r++) {
            int off = 0;
            for (float[][] m : matrices) {
                if (m[r].length != m[0].length) throw new IllegalArgumentException("ragged concat matrix");
                System.arraycopy(m[r], 0, out[r], off, m[r].length);
                off += m[r].length;
            }
        }
        return out;
    }

    /**
     * Qwen3-VL's pre-transformer spatial permutation. Token count and width do
     * not change; 2x2 cells become consecutive so a later reshape by four is
     * equivalent to llama.cpp's contiguous spatial merger.
     */
    public static float[][] qwenSpatialReorder(float[][] x, int gridW, int gridH, int merge) {
        if (merge <= 0 || gridW % merge != 0 || gridH % merge != 0 || x.length != gridW * gridH) {
            throw new IllegalArgumentException("invalid Qwen spatial reorder grid");
        }
        int d = x[0].length;
        float[][] out = new float[x.length][d];
        int o = 0;
        for (int gy = 0; gy < gridH; gy += merge) {
            for (int gx = 0; gx < gridW; gx += merge) {
                for (int my = 0; my < merge; my++) {
                    for (int mx = 0; mx < merge; mx++) {
                        float[] src = x[(gy + my) * gridW + gx + mx];
                        System.arraycopy(src, 0, out[o++], 0, d);
                    }
                }
            }
        }
        return out;
    }

    /** Consecutive-token reshape used by Qwen3-VL merger/DeepStack. */
    public static float[][] mergeConsecutive(float[][] x, int factor) {
        if (x == null || x.length == 0 || factor <= 0 || x.length % factor != 0) {
            throw new IllegalArgumentException("invalid consecutive merge");
        }
        int d = x[0].length;
        float[][] out = new float[x.length / factor][Math.multiplyExact(d, factor)];
        for (int r = 0; r < out.length; r++) {
            for (int f = 0; f < factor; f++) {
                if (x[r * factor + f].length != d) throw new IllegalArgumentException("ragged merge input");
                System.arraycopy(x[r * factor + f], 0, out[r], f * d, d);
            }
        }
        return out;
    }

    /** Bilinear align-corners resize of a square learned 2-D position table. */
    public static float[][] resizePositionBilinearAlignCorners(float[][] source, int targetW, int targetH) {
        if (source == null || source.length == 0 || targetW <= 0 || targetH <= 0) throw new IllegalArgumentException("invalid position resize");
        int srcSide = (int) Math.round(Math.sqrt(source.length));
        if (srcSide * srcSide != source.length) throw new IllegalArgumentException("position table is not square");
        int d = source[0].length;
        float[][] out = new float[targetW * targetH][d];
        for (int y = 0; y < targetH; y++) {
            double sy = targetH == 1 ? 0.0 : (double) y * (srcSide - 1) / (targetH - 1);
            int y0 = (int) Math.floor(sy), y1 = Math.min(srcSide - 1, y0 + 1);
            double fy = sy - y0;
            for (int x0t = 0; x0t < targetW; x0t++) {
                double sx = targetW == 1 ? 0.0 : (double) x0t * (srcSide - 1) / (targetW - 1);
                int x0 = (int) Math.floor(sx), x1 = Math.min(srcSide - 1, x0 + 1);
                double fx = sx - x0;
                float[] dst = out[y * targetW + x0t];
                float[] p00 = source[y0 * srcSide + x0];
                float[] p01 = source[y0 * srcSide + x1];
                float[] p10 = source[y1 * srcSide + x0];
                float[] p11 = source[y1 * srcSide + x1];
                for (int c = 0; c < d; c++) {
                    double top = p00[c] + (p01[c] - p00[c]) * fx;
                    double bot = p10[c] + (p11[c] - p10[c]) * fx;
                    dst[c] = (float) (top + (bot - top) * fy);
                }
            }
        }
        return out;
    }

    /**
     * CPU reference for Qwen3-VL vision M-RoPE. The four coordinate streams
     * are y,x,y,x and are consumed in four equal rotary sections, matching the
     * qwen3vl vision graph's d_head/4 section declaration.
     */
    public static void qwenVisionMropeInPlace(float[][] x, int heads, int gridW, int gridH, int merge) {
        if (x == null || x.length != gridW * gridH || heads <= 0 || merge <= 0) throw new IllegalArgumentException("invalid vision M-RoPE input");
        int hidden = x[0].length;
        if (hidden % heads != 0) throw new IllegalArgumentException("vision M-RoPE head geometry");
        int dHead = hidden / heads;
        // llama.cpp qwen3vl: n_dims=d_head/2 and GGML_ROPE_TYPE_VISION.
        // rope_vision pairs channel k with k+n_dims and uses the first half
        // of the rotary sectors for H, the second for W.
        int nDims = dHead / 2;
        if (dHead != nDims * 2 || (nDims & 1) != 0) throw new IllegalArgumentException("unsupported Qwen3-VL head dimension=" + dHead);
        int section = nDims / 2;
        double thetaScale = Math.pow(10000.0, -2.0 / nDims);
        int token = 0;
        for (int gy = 0; gy < gridH; gy += merge) for (int gx = 0; gx < gridW; gx += merge) {
            for (int my = 0; my < merge; my++) for (int mx = 0; mx < merge; mx++, token++) {
                int py = gy + my, px = gx + mx;
                float[] row = x[token];
                for (int h = 0; h < heads; h++) {
                    int off = h * dHead;
                    for (int k = 0; k < nDims; k++) {
                        int p = k < section ? k : k - section;
                        int pos = k < section ? py : px;
                        double angle = pos * Math.pow(thetaScale, p);
                        double cs = Math.cos(angle), sn = Math.sin(angle);
                        int a = off + k, b = off + k + nDims;
                        float va = row[a], vb = row[b];
                        row[a] = (float) (va * cs - vb * sn);
                        row[b] = (float) (va * sn + vb * cs);
                    }
                }
            }
        }
    }

}
