package cl.mc3d.kai.multimodal;

import cl.mc3d.kai.llama.KAICudaQ4KRuntime;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;

/**
 * V6.32.0 CPU tensor reference/failover for llama.cpp qwen3vl_merger MMProj.
 *
 * <p>Unlike V6.32.0's transparent scalar reference, this path keeps fused
 * QKV, evaluates softmax exactly once per query/head, uses a Vector-API GEMM
 * backend and emits per-layer telemetry. CPU remains the permanent authority
 * for future CUDA vision certification.</p>
 */
public final class KAIQwen3VLVisionEncoderCpu {
    private final KAIMmprojCpuModel model;

    public KAIQwen3VLVisionEncoderCpu(KAIMmprojCpuModel model) {
        if (model == null || !model.isQwen3Vl()) throw new IllegalArgumentException("not a qwen3vl MMProj");
        this.model = model;
    }

    public float[][] encode(Path imagePath) {
        return encodeDetailed(imagePath).embeddings();
    }

    public Encoded encodeDetailed(Path imagePath) {
        return encodeDetailed(imagePath, 0);
    }

    public Encoded encodeDetailed(Path imagePath, int maxPixelsOverride) {
        final long totalStart = System.nanoTime();
        final int patch = positive(model.patchSize(), "patch size");
        final int merge = positive(model.spatialMergeSize(), "spatial merge");
        final int hidden = positive(model.visionEmbedding(), "vision embedding");
        final int heads = positive(model.headCount(), "vision heads");
        final int blocks = positive(model.blockCount(), "vision blocks");
        if (hidden % heads != 0) throw new IllegalArgumentException("Qwen3-VL hidden/head mismatch");

        System.out.printf(Locale.ROOT,
                "[KAI-QWEN3VL-CPU] BEGIN image=%s blocks=%d hidden=%d heads=%d patch=%d merge=%d backend=TENSOR_CPU_V6.32.0 %s weightCacheEntries=%d authority=CPU_REFERENCE_FAILOVER%n",
                imagePath, blocks, hidden, heads, patch, merge, KAIVisionCpuTensorEngine.runtimeDescription(), model.largeWeightCacheEntries());

        long t = System.nanoTime();
        int configuredMaxPixels = model.imageMaxPixels();
        int effectiveMaxPixels = maxPixelsOverride > 0
                ? (configuredMaxPixels > 0 ? Math.min(configuredMaxPixels, maxPixelsOverride) : maxPixelsOverride)
                : configuredMaxPixels;
        KAIImageTensor image = KAIImagePreprocessorCpu.decodeQwenDynamic(
                imagePath, patch, merge, model.imageMinPixels(), effectiveMaxPixels,
                model.imageMean(), model.imageStd());
        final int gridW = image.width() / patch;
        final int gridH = image.height() / patch;
        if (gridW % merge != 0 || gridH % merge != 0) throw new IllegalArgumentException("Qwen3-VL grid must be merge-aligned");
        final int rawTokens = Math.multiplyExact(gridW, gridH);
        final int mergedTokens = rawTokens / Math.multiplyExact(merge, merge);
        logStage("preprocess", t, "image=" + image.width() + "x" + image.height()
                + " grid=" + gridW + "x" + gridH + " rawTokens=" + rawTokens + " mergedTokens=" + mergedTokens);

        t = System.nanoTime();
        KAIVisionCpuTensorEngine.Matrix patches = KAIVisionCpuTensorEngine.patchify(image, patch);
        KAIVisionCpuTensorEngine.Matrix x = temporalPatchEmbedding(patches, hidden, patch);
        x = KAIVisionCpuTensorEngine.qwenSpatialReorder(x, gridW, gridH, merge);
        logStage("patchEmbedding", t, "tokens=" + x.rows + " width=" + x.cols);

        t = System.nanoTime();
        addResizedPosition(x, gridW, gridH, merge, hidden);
        logStage("position", t, "tokens=" + x.rows);

        if (model.hasTensor("v.pre_ln.weight")) {
            t = System.nanoTime();
            x = KAIVisionCpuTensorEngine.layerNorm(x, model.vector("v.pre_ln.weight"),
                    model.optionalVector("v.pre_ln.bias"), model.layerNormEpsilon());
            logStage("preLayerNorm", t, "width=" + x.cols);
        }

        List<KAIVisionCpuTensorEngine.Matrix> deepstack = new ArrayList<>();
        final int mergeFactor = Math.multiplyExact(merge, merge);
        for (int layer = 0; layer < blocks; layer++) {
            LayerResult lr = transformerBlock(x, layer, hidden, heads, gridW, gridH, merge);
            x = lr.output;
            System.out.printf(Locale.ROOT,
                    "[KAI-QWEN3VL-LAYER] layer=%02d/%02d tokens=%d backend=%s norm1.ms=%.3f qkv.ms=%.3f mrope.ms=%.3f attention.ms=%.3f attnOut.ms=%.3f norm2.ms=%.3f ffnUp.ms=%.3f gelu.ms=%.3f ffnDown.ms=%.3f total.ms=%.3f%n",
                    layer, blocks - 1, x.rows, lr.backend,
                    lr.norm1Ms, lr.qkvMs, lr.mropeMs, lr.attentionMs, lr.attnOutMs,
                    lr.norm2Ms, lr.ffnUpMs, lr.geluMs, lr.ffnDownMs, lr.totalMs);

            if (model.isDeepstackLayer(layer)) {
                long dsStart = System.nanoTime();
                KAIVisionCpuTensorEngine.Matrix feat = KAIVisionCpuTensorEngine.mergeConsecutive(x, mergeFactor);
                String p = "v.deepstack." + layer + ".";
                feat = visionMlpGpuOrCpu(feat,
                        p + "norm.weight", p + "norm.bias",
                        p + "fc1.weight", p + "fc1.bias",
                        p + "fc2.weight", p + "fc2.bias");
                deepstack.add(feat);
                System.out.printf(Locale.ROOT,
                        "[KAI-QWEN3VL-DEEPSTACK] layer=%d index=%d tokens=%d width=%d ms=%.3f%n",
                        layer, deepstack.size() - 1, feat.rows, feat.cols, msSince(dsStart));
            }
        }

        if (model.hasTensor("v.post_ln.weight")) {
            t = System.nanoTime();
            x = KAIVisionCpuTensorEngine.layerNorm(x, model.vector("v.post_ln.weight"),
                    model.optionalVector("v.post_ln.bias"), model.layerNormEpsilon());
            logStage("postLayerNorm", t, "width=" + x.cols);
        }

        t = System.nanoTime();
        KAIVisionCpuTensorEngine.Matrix merged = KAIVisionCpuTensorEngine.mergeConsecutive(x, mergeFactor);
        KAIVisionCpuTensorEngine.Matrix base = visionMlpGpuOrCpu(merged,
                null, null, "mm.0.weight", "mm.0.bias", "mm.2.weight", "mm.2.bias");
        logStage("merger", t, "tokens=" + base.rows + " width=" + base.cols);

        KAIVisionCpuTensorEngine.Matrix output = base;
        if (!deepstack.isEmpty()) {
            KAIVisionCpuTensorEngine.Matrix[] parts = new KAIVisionCpuTensorEngine.Matrix[1 + deepstack.size()];
            parts[0] = base;
            for (int i = 0; i < deepstack.size(); i++) parts[i + 1] = deepstack.get(i);
            output = KAIVisionCpuTensorEngine.concatColumns(parts);
        }

        float[][] rows = KAIVisionCpuTensorEngine.toRows(output);
        System.out.printf(Locale.ROOT,
                "[KAI-QWEN3VL-CPU] END image=%dx%d grid=%dx%d rawPatches=%d mergedTokens=%d hidden=%d projection=%d deepstack=%d outputWidth=%d total.ms=%.3f authority=CPU_REFERENCE_V6.32.0%n",
                image.width(), image.height(), gridW, gridH, rawTokens, output.rows, hidden,
                model.projectionDim(), deepstack.size(), output.cols, msSince(totalStart));
        return new Encoded(rows, gridW / merge, gridH / merge);
    }

    public record Encoded(float[][] embeddings, int decoderGridX, int decoderGridY) {
        public Encoded {
            if (embeddings == null || embeddings.length == 0 || decoderGridX <= 0 || decoderGridY <= 0) {
                throw new IllegalArgumentException("invalid Qwen3-VL encoded image");
            }
            if (embeddings.length != Math.multiplyExact(decoderGridX, decoderGridY)) {
                throw new IllegalArgumentException("Qwen3-VL embedding/grid mismatch: embeddings="
                        + embeddings.length + " grid=" + decoderGridX + "x" + decoderGridY);
            }
        }
    }

    private KAIVisionCpuTensorEngine.Matrix temporalPatchEmbedding(
            KAIVisionCpuTensorEngine.Matrix patches, int hidden, int patch) {
        String w0Name = required("v.patch_embd.weight");
        String w1Name = required("v.patch_embd.weight.1");
        int patchElements = 3 * patch * patch;
        float[] w0 = flattenPatch(model.tensorFloats(w0Name), model.shape(w0Name), hidden, patchElements);
        float[] w1 = flattenPatch(model.tensorFloats(w1Name), model.shape(w1Name), hidden, patchElements);
        // Still image: llama.cpp feeds the same frame into both temporal halves.
        // Fuse W0*x + W1*x into (W0+W1)*x to avoid a second full GEMM.
        float[] combined = new float[w0.length];
        for (int i = 0; i < combined.length; i++) combined[i] = w0[i] + w1[i];
        float[] bias = model.optionalVector("v.patch_embd.bias");
        if (bias == null || bias.length != hidden) throw new IllegalArgumentException("Qwen3-VL patch bias missing/invalid");
        return KAIVisionCpuTensorEngine.gemm(patches, combined, hidden, patchElements, bias);
    }

    private void addResizedPosition(KAIVisionCpuTensorEngine.Matrix x,
                                    int gridW, int gridH, int merge, int hidden) {
        KAIMmprojCpuModel.Matrix pos0 = model.matrix(required("v.position_embd.weight"));
        if (pos0.cols() != hidden) throw new IllegalArgumentException("Qwen3-VL position width mismatch");
        KAIVisionCpuTensorEngine.Matrix pos = KAIVisionCpuTensorEngine.fromModelMatrix(pos0);
        KAIVisionCpuTensorEngine.Matrix resized = KAIVisionCpuTensorEngine.resizePositionBilinearAlignCorners(pos, gridW, gridH);
        resized = KAIVisionCpuTensorEngine.qwenSpatialReorder(resized, gridW, gridH, merge);
        KAIVisionCpuTensorEngine.addInPlace(x, resized);
    }

    /**
     * V6.32.0: full resident GPU block. Layer 0 is executed once on both paths
     * for a fresh whole-block numerical gate. CPU V6.32.0 remains the permanent
     * failover authority.
     */
    private LayerResult transformerBlock(KAIVisionCpuTensorEngine.Matrix x, int layer, int hidden,
                                         int heads, int gridW, int gridH, int merge) {
        String p="v.blk."+layer+".";
        KAIMmprojCpuModel.Matrix qkvW=model.matrix(required(p+"attn_qkv.weight"));
        KAIMmprojCpuModel.Matrix outW=model.matrix(required(p+"attn_out.weight"));
        KAIMmprojCpuModel.Matrix upW=model.matrix(required(p+"ffn_up.weight"));
        KAIMmprojCpuModel.Matrix downW=model.matrix(required(p+"ffn_down.weight"));
        int ffnWidth=upW.rows();
        if(upW.cols()!=hidden||downW.rows()!=hidden||downW.cols()!=ffnWidth)
            throw new IllegalArgumentException("Qwen3-VL FFN geometry mismatch at layer "+layer);

        KAICudaQ4KRuntime.VisionBlockResult gpu=KAICudaQ4KRuntime.executeVisionQwenBlock(
                x.data,x.rows,hidden,heads,gridW,gridH,merge,model.layerNormEpsilon(),
                model.vector(required(p+"ln1.weight")),model.optionalVector(p+"ln1.bias"),
                qkvW.values(),model.optionalVector(p+"attn_qkv.bias"),
                outW.values(),model.optionalVector(p+"attn_out.bias"),
                model.vector(required(p+"ln2.weight")),model.optionalVector(p+"ln2.bias"),
                upW.values(),ffnWidth,model.optionalVector(p+"ffn_up.bias"),
                downW.values(),model.optionalVector(p+"ffn_down.bias"));

        if(gpu==null)return transformerBlockCpu(x,layer,hidden,heads,gridW,gridH,merge);

        boolean certified=Boolean.getBoolean("kai.cuda.vision.block.certified");
        boolean selected=Boolean.getBoolean("kai.cuda.vision.block.selected");
        if(!certified){
            LayerResult cpu=transformerBlockCpu(x,layer,hidden,heads,gridW,gridH,merge);
            double ma=maxAbs(cpu.output.data,gpu.output());
            double mr=maxRel(cpu.output.data,gpu.output());
            boolean pass=Double.isFinite(ma)&&Double.isFinite(mr)&&(ma<=5e-3||mr<=5e-3);
            KAICudaQ4KRuntime.noteVisionBlockCertification(pass,ma,mr,gpu.totalMs(),cpu.totalMs);
            if(!pass)return cpu;
            selected=Boolean.getBoolean("kai.cuda.vision.block.selected");
        }
        if(!selected)return transformerBlockCpu(x,layer,hidden,heads,gridW,gridH,merge);

        System.out.printf(Locale.ROOT,
                "[KAI-QWEN3VL-GPU-BLOCK] layer=%02d tokens=%d hidden=%d heads=%d total.ms=%.3f device.ms=%.3f authority=GPU_RESIDENT_CERTIFIED_BASE_V6.32.0%n",
                layer,x.rows,hidden,heads,gpu.totalMs(),gpu.gpuMs());
        return new LayerResult(new KAIVisionCpuTensorEngine.Matrix(x.rows,hidden,gpu.output()),
                0,0,0,0,0,0,0,0,0,gpu.totalMs(),"GPU_RESIDENT");
    }

    private static double maxAbs(float[] a,float[] b){
        if(a==null||b==null||a.length!=b.length)return Double.POSITIVE_INFINITY;
        double m=0.0;for(int i=0;i<a.length;i++)m=Math.max(m,Math.abs((double)a[i]-b[i]));return m;
    }
    private static double maxRel(float[] a,float[] b){
        if(a==null||b==null||a.length!=b.length)return Double.POSITIVE_INFINITY;
        double m=0.0;for(int i=0;i<a.length;i++){double den=Math.abs((double)a[i])+1e-5;m=Math.max(m,Math.abs((double)a[i]-b[i])/den);}return m;
    }

    private LayerResult transformerBlockCpu(KAIVisionCpuTensorEngine.Matrix x, int layer, int hidden,
                                         int heads, int gridW, int gridH, int merge) {
        String oldGemm=System.getProperty("kai.cuda.vision.gemm.disabled");
        String oldAux=System.getProperty("kai.cuda.vision.aux.disabled");
        try {
            System.setProperty("kai.cuda.vision.gemm.disabled","true");
            System.setProperty("kai.cuda.vision.aux.disabled","true");
            return transformerBlockCpuExact(x,layer,hidden,heads,gridW,gridH,merge);
        } finally {
            if(oldGemm==null)System.clearProperty("kai.cuda.vision.gemm.disabled");else System.setProperty("kai.cuda.vision.gemm.disabled",oldGemm);
            if(oldAux==null)System.clearProperty("kai.cuda.vision.aux.disabled");else System.setProperty("kai.cuda.vision.aux.disabled",oldAux);
        }
    }

    private LayerResult transformerBlockCpuExact(KAIVisionCpuTensorEngine.Matrix x, int layer, int hidden,
                                         int heads, int gridW, int gridH, int merge) {
        final long total = System.nanoTime();
        String p = "v.blk." + layer + ".";

        long s = System.nanoTime();
        progress(layer, "norm1", "BEGIN");
        KAIVisionCpuTensorEngine.Matrix n1 = KAIVisionCpuTensorEngine.layerNorm(x,
                model.vector(required(p + "ln1.weight")), model.optionalVector(p + "ln1.bias"),
                model.layerNormEpsilon());
        double norm1 = msSince(s);
        progress(layer, "norm1", String.format(Locale.ROOT, "END ms=%.3f", norm1));

        s = System.nanoTime();
        progress(layer, "qkv", "BEGIN");
        KAIMmprojCpuModel.Matrix qkvW = model.matrix(required(p + "attn_qkv.weight"));
        if (qkvW.cols() != hidden || qkvW.rows() != hidden * 3) {
            throw new IllegalArgumentException("Qwen3-VL fused QKV geometry mismatch at layer " + layer
                    + ": " + qkvW.rows() + "x" + qkvW.cols());
        }
        KAIVisionCpuTensorEngine.Matrix qkv = KAIVisionCpuTensorEngine.gemm(
                n1, qkvW.values(), qkvW.rows(), qkvW.cols(), model.optionalVector(p + "attn_qkv.bias"));
        double qkvMs = msSince(s);
        progress(layer, "qkv", String.format(Locale.ROOT, "END ms=%.3f", qkvMs));

        s = System.nanoTime();
        KAIVisionCpuTensorEngine.qwenVisionMropeFusedQkvInPlace(qkv, hidden, heads, gridW, gridH, merge);
        double mropeMs = msSince(s);

        s = System.nanoTime();
        progress(layer, "attention", "BEGIN");
        KAIVisionCpuTensorEngine.Matrix attn = KAIVisionCpuTensorEngine.attentionFusedQkv(qkv, hidden, heads);
        double attentionMs = msSince(s);
        progress(layer, "attention", String.format(Locale.ROOT, "END ms=%.3f", attentionMs));

        s = System.nanoTime();
        attn = linear(attn, required(p + "attn_out.weight"), p + "attn_out.bias");
        KAIVisionCpuTensorEngine.addInPlace(attn, x);
        KAIVisionCpuTensorEngine.Matrix r1 = attn;
        double attnOutMs = msSince(s);

        s = System.nanoTime();
        KAIVisionCpuTensorEngine.Matrix n2 = KAIVisionCpuTensorEngine.layerNorm(r1,
                model.vector(required(p + "ln2.weight")), model.optionalVector(p + "ln2.bias"),
                model.layerNormEpsilon());
        double norm2Ms = msSince(s);

        s = System.nanoTime();
        progress(layer, "ffnUp", "BEGIN");
        KAIVisionCpuTensorEngine.Matrix ff = linear(n2, required(p + "ffn_up.weight"), p + "ffn_up.bias");
        double ffnUpMs = msSince(s);
        progress(layer, "ffnUp", String.format(Locale.ROOT, "END ms=%.3f", ffnUpMs));

        s = System.nanoTime();
        KAIVisionCpuTensorEngine.geluInPlace(ff);
        double geluMs = msSince(s);

        s = System.nanoTime();
        progress(layer, "ffnDown", "BEGIN");
        ff = linear(ff, required(p + "ffn_down.weight"), p + "ffn_down.bias");
        KAIVisionCpuTensorEngine.addInPlace(ff, r1);
        double ffnDownMs = msSince(s);
        progress(layer, "ffnDown", String.format(Locale.ROOT, "END ms=%.3f", ffnDownMs));

        return new LayerResult(ff, norm1, qkvMs, mropeMs, attentionMs, attnOutMs,
                norm2Ms, ffnUpMs, geluMs, ffnDownMs, msSince(total), "CPU_REFERENCE");
    }

    private KAIVisionCpuTensorEngine.Matrix visionMlpGpuOrCpu(
            KAIVisionCpuTensorEngine.Matrix input,
            String normWeightName, String normBiasName,
            String w1Name, String b1Name, String w2Name, String b2Name) {
        KAIMmprojCpuModel.Matrix w1=model.matrix(required(w1Name));
        KAIMmprojCpuModel.Matrix w2=model.matrix(required(w2Name));
        if(w1.cols()!=input.cols||w2.cols()!=w1.rows())
            throw new IllegalArgumentException("Qwen3-VL MLP geometry mismatch: "+w1Name+" / "+w2Name);
        float[] ng=normWeightName==null?null:model.vector(required(normWeightName));
        float[] nb=normWeightName==null?null:model.optionalVector(normBiasName);
        KAICudaQ4KRuntime.VisionMlpResult gpu=KAICudaQ4KRuntime.executeVisionMlpChain(
                input.data,input.rows,input.cols,ng,nb,model.layerNormEpsilon(),
                w1.values(),w1.rows(),model.optionalVector(b1Name),
                w2.values(),w2.rows(),model.optionalVector(b2Name));
        if(gpu==null)return visionMlpCpu(input,normWeightName,normBiasName,w1Name,b1Name,w2Name,b2Name);
        boolean certified=Boolean.getBoolean("kai.cuda.vision.mlp."+gpu.key()+".certified");
        boolean selected=Boolean.getBoolean("kai.cuda.vision.mlp."+gpu.key()+".selected");
        if(!certified){
            long cpuStart=System.nanoTime();
            KAIVisionCpuTensorEngine.Matrix cpu=visionMlpCpu(input,normWeightName,normBiasName,w1Name,b1Name,w2Name,b2Name);
            double cpuMs=msSince(cpuStart),ma=maxAbs(cpu.data,gpu.output()),mr=maxRel(cpu.data,gpu.output());
            boolean pass=Double.isFinite(ma)&&Double.isFinite(mr)&&(ma<=5e-3||mr<=5e-3);
            KAICudaQ4KRuntime.noteVisionMlpCertification(gpu.key(),pass,ma,mr,gpu.totalMs(),cpuMs);
            if(!pass)return cpu;
            selected=Boolean.getBoolean("kai.cuda.vision.mlp."+gpu.key()+".selected");
            if(!selected)return cpu;
        }
        if(!selected)return visionMlpCpu(input,normWeightName,normBiasName,w1Name,b1Name,w2Name,b2Name);
        System.out.printf(Locale.ROOT,"[KAI-QWEN3VL-GPU-MLP] key=%s rows=%d in=%d out=%d total.ms=%.3f device.ms=%.3f authority=GPU_RESIDENT_CERTIFIED_BASE_V6.32.0%n",
                gpu.key(),input.rows,input.cols,w2.rows(),gpu.totalMs(),gpu.gpuMs());
        return new KAIVisionCpuTensorEngine.Matrix(input.rows,w2.rows(),gpu.output());
    }

    private KAIVisionCpuTensorEngine.Matrix visionMlpCpu(
            KAIVisionCpuTensorEngine.Matrix input,
            String normWeightName,String normBiasName,
            String w1Name,String b1Name,String w2Name,String b2Name){
        KAIVisionCpuTensorEngine.Matrix x=input;
        // Explicit CPU authority for whole-chain certification: temporarily
        // disable GPU auxiliary promotion so the reference cannot recurse back.
        String old=System.getProperty("kai.cuda.vision.aux.disabled");
        String oldGemm=System.getProperty("kai.cuda.vision.gemm.disabled");
        try{
            System.setProperty("kai.cuda.vision.aux.disabled","true");
            System.setProperty("kai.cuda.vision.gemm.disabled","true");
            if(normWeightName!=null)x=KAIVisionCpuTensorEngine.layerNorm(x,model.vector(required(normWeightName)),model.optionalVector(normBiasName),model.layerNormEpsilon());
            x=linear(x,w1Name,b1Name);KAIVisionCpuTensorEngine.geluInPlace(x);x=linear(x,w2Name,b2Name);return x;
        }finally{
            if(old==null)System.clearProperty("kai.cuda.vision.aux.disabled");else System.setProperty("kai.cuda.vision.aux.disabled",old);
            if(oldGemm==null)System.clearProperty("kai.cuda.vision.gemm.disabled");else System.setProperty("kai.cuda.vision.gemm.disabled",oldGemm);
        }
    }

    private KAIVisionCpuTensorEngine.Matrix linear(KAIVisionCpuTensorEngine.Matrix x, String wName, String bName) {
        KAIMmprojCpuModel.Matrix w = model.matrix(wName);
        return KAIVisionCpuTensorEngine.gemm(x, w.values(), w.rows(), w.cols(), model.optionalVector(bName));
    }

    private String required(String name) {
        if (!model.hasTensor(name)) throw new IllegalArgumentException("Qwen3-VL MMProj tensor missing: " + name);
        return name;
    }

    private static float[] flattenPatch(float[] raw, long[] shape, int hidden, int patchElements) {
        long total = 1;
        for (long v : shape) total = Math.multiplyExact(total, v);
        if (total != (long) hidden * patchElements) throw new IllegalArgumentException("Qwen3-VL patch weight geometry mismatch: " + Arrays.toString(shape));
        if (shape.length == 4 && shape[shape.length - 1] == hidden) return raw;
        if (shape.length == 2 && shape[0] == patchElements && shape[1] == hidden) return raw;
        throw new UnsupportedOperationException("V6.32.0 unsupported Qwen3-VL patch tensor layout=" + Arrays.toString(shape));
    }

    private static int positive(int x, String what) {
        if (x <= 0) throw new IllegalArgumentException("invalid/missing " + what + ": " + x);
        return x;
    }


    private static void progress(int layer, String stage, String state) {
        System.out.printf(Locale.ROOT, "[KAI-QWEN3VL-PROGRESS] layer=%02d stage=%s %s%n", layer, stage, state);
        System.out.flush();
    }

    private static double msSince(long start) {
        return (System.nanoTime() - start) / 1_000_000.0;
    }

    private static void logStage(String stage, long start, String detail) {
        System.out.printf(Locale.ROOT, "[KAI-QWEN3VL-STAGE] stage=%s ms=%.3f %s%n", stage, msSince(start), detail);
    }

    private record LayerResult(
            KAIVisionCpuTensorEngine.Matrix output,
            double norm1Ms, double qkvMs, double mropeMs, double attentionMs,
            double attnOutMs, double norm2Ms, double ffnUpMs,
            double geluMs, double ffnDownMs, double totalMs, String backend) { }
}
