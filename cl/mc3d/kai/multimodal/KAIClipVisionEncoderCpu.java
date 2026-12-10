package cl.mc3d.kai.multimodal;

import java.nio.file.Path;
import java.util.Arrays;

/**
 * V6.32.0 scalar CPU reference for the common llama.cpp CLIP/LLaVA GGUF
 * tensor layout (v.patch_embd, v.blk.N.*, mm.0/mm.2).  This is deliberately
 * correctness-first and becomes the numerical authority for later GPU kernels.
 */
public final class KAIClipVisionEncoderCpu {
    private final KAIMmprojCpuModel model;

    public KAIClipVisionEncoderCpu(KAIMmprojCpuModel model) {
        this.model = model;
    }

    public float[][] encode(Path imagePath) {
        int imageSize = requirePositive(model.imageSize(), "clip.vision.image_size");
        int patch = requirePositive(model.patchSize(), "clip.vision.patch_size");
        int hidden = requirePositive(model.visionEmbedding(), "clip.vision.embedding_length");
        int heads = requirePositive(model.headCount(), "clip.vision.attention.head_count");
        int blocks = requirePositive(model.blockCount(), "clip.vision.block_count");
        if (hidden % heads != 0) throw new IllegalArgumentException("vision hidden/head mismatch");

        KAIImageTensor image = KAIImagePreprocessorCpu.decodeFixed(
                imagePath, imageSize, imageSize, model.imageMean(), model.imageStd());
        float[][] patches = KAIVisionCpuPrimitives.patchify(image, patch);
        float[][] x = patchEmbedding(patches, hidden, patch);
        int grid = imageSize / patch;

        x = addPositionAndOptionalClass(x, hidden);
        if (model.hasTensor("v.pre_ln.weight")) {
            x = KAIVisionCpuPrimitives.layerNorm(x,
                    model.vector("v.pre_ln.weight"), optionalVector("v.pre_ln.bias"),
                    model.layerNormEpsilon());
        }

        int featureLayer = model.featureLayer();
        if (featureLayer < 0) featureLayer = blocks + featureLayer;
        if (featureLayer < 0 || featureLayer >= blocks) featureLayer = blocks - 1;
        float[][] feature = null;
        for (int layer = 0; layer < blocks; layer++) {
            x = transformerBlock(x, layer, hidden, heads);
            if (layer == featureLayer) feature = KAIVisionCpuPrimitives.copy(x);
        }
        if (feature == null) feature = x;

        // Most LLaVA projectors consume patch tokens, not CLS.
        int patchCount = grid * grid;
        if (feature.length == patchCount + 1) feature = Arrays.copyOfRange(feature, 1, feature.length);

        if (model.hasTensor("v.post_ln.weight")) {
            feature = KAIVisionCpuPrimitives.layerNorm(feature,
                    model.vector("v.post_ln.weight"), optionalVector("v.post_ln.bias"),
                    model.layerNormEpsilon());
        }
        return projector(feature, grid, hidden);
    }

    private float[][] patchEmbedding(float[][] patches, int hidden, int patch) {
        if (!model.hasTensor("v.patch_embd.weight")) {
            throw new IllegalArgumentException("MMProj missing v.patch_embd.weight");
        }
        long[] shape = model.shape("v.patch_embd.weight");
        float[] raw = model.tensorFloats("v.patch_embd.weight");
        int patchElements = patch * patch * 3;
        float[] weights = flattenPatchWeights(raw, shape, hidden, patchElements);
        float[] bias = optionalVector("v.patch_embd.bias");
        return KAIVisionCpuPrimitives.gemm(patches, weights, hidden, patchElements, bias);
    }

    private static float[] flattenPatchWeights(float[] raw, long[] shape, int hidden, int patchElements) {
        long total = 1;
        for (long v : shape) total = Math.multiplyExact(total, v);
        if (total != (long) hidden * patchElements) throw new IllegalArgumentException("patch weight geometry mismatch");
        // Standard GGUF layout is [patch, patch, 3, hidden], so each output
        // channel owns one contiguous patch vector.  Also accept [input, hidden].
        if ((shape.length == 4 && shape[shape.length - 1] == hidden)
                || (shape.length == 2 && shape[0] == patchElements && shape[1] == hidden)) {
            return raw;
        }
        throw new UnsupportedOperationException(
                "V6.32.0 unsupported patch tensor layout=" + Arrays.toString(shape));
    }

    private float[][] addPositionAndOptionalClass(float[][] patches, int hidden) {
        float[][] x = patches;
        boolean classToken = model.hasTensor("v.class_embd") || model.hasTensor("v.class_embd.weight");
        if (classToken) {
            String name = model.hasTensor("v.class_embd") ? "v.class_embd" : "v.class_embd.weight";
            float[] cls = model.tensorFloats(name);
            if (cls.length != hidden) throw new IllegalArgumentException("class embedding width mismatch");
            float[][] withClass = new float[x.length + 1][hidden];
            System.arraycopy(cls, 0, withClass[0], 0, hidden);
            for (int i = 0; i < x.length; i++) System.arraycopy(x[i], 0, withClass[i + 1], 0, hidden);
            x = withClass;
        }
        if (model.hasTensor("v.position_embd.weight")) {
            KAIMmprojCpuModel.Matrix pos = model.matrix("v.position_embd.weight");
            if (pos.rows() != x.length || pos.cols() != hidden) {
                throw new UnsupportedOperationException(
                        "V6.32.0 fixed-position CPU reference requires exact position count; expected "
                        + x.length + "x" + hidden + " got " + pos.rows() + "x" + pos.cols());
            }
            float[][] p = rows(pos);
            KAIVisionCpuPrimitives.addPositionInPlace(x, p);
        }
        return x;
    }

    private float[][] transformerBlock(float[][] x, int layer, int hidden, int heads) {
        String p = "v.blk." + layer + ".";
        float[][] n1 = KAIVisionCpuPrimitives.layerNorm(
                x, model.vector(p + "ln1.weight"), optionalVector(p + "ln1.bias"), model.layerNormEpsilon());
        float[][] q = linear(n1, p + "attn_q.weight", p + "attn_q.bias");
        float[][] k = linear(n1, p + "attn_k.weight", p + "attn_k.bias");
        float[][] v = linear(n1, p + "attn_v.weight", p + "attn_v.bias");
        float[][] a = KAIVisionCpuPrimitives.attention(q, k, v, heads);
        a = linear(a, p + "attn_out.weight", p + "attn_out.bias");
        float[][] r1 = KAIVisionCpuPrimitives.add(x, a);

        float[][] n2 = KAIVisionCpuPrimitives.layerNorm(
                r1, model.vector(p + "ln2.weight"), optionalVector(p + "ln2.bias"), model.layerNormEpsilon());
        float[][] ff = linear(n2, p + "ffn_up.weight", p + "ffn_up.bias");
        if (model.useGelu()) KAIVisionCpuPrimitives.geluInPlace(ff);
        else KAIVisionCpuPrimitives.quickGeluInPlace(ff);
        ff = linear(ff, p + "ffn_down.weight", p + "ffn_down.bias");
        return KAIVisionCpuPrimitives.add(r1, ff);
    }

    private float[][] projector(float[][] feature, int grid, int hidden) {
        if (!model.hasTensor("mm.0.weight")) {
            // Some projector types expose already projected vision features.
            int projection = model.projectionDim();
            if (projection == hidden || projection <= 0) return feature;
            throw new UnsupportedOperationException("MMProj has no mm.0.weight and feature width != projection dim");
        }
        KAIMmprojCpuModel.Matrix first = model.matrix("mm.0.weight");
        float[][] input = feature;
        if (first.cols() == hidden * 4) {
            if (feature.length != grid * grid) throw new IllegalArgumentException("2x2 merge requires patch-only grid");
            input = KAIVisionCpuPrimitives.spatialMerge2x2(feature, grid, grid);
        } else if (first.cols() != hidden) {
            throw new UnsupportedOperationException(
                    "V6.32.0 projector input width unsupported: " + first.cols() + " visionHidden=" + hidden);
        }
        float[][] out = KAIVisionCpuPrimitives.gemm(input, first.values(), first.rows(), first.cols(), optionalVector("mm.0.bias"));
        KAIVisionCpuPrimitives.geluInPlace(out);
        if (model.hasTensor("mm.2.weight")) {
            KAIMmprojCpuModel.Matrix second = model.matrix("mm.2.weight");
            out = KAIVisionCpuPrimitives.gemm(out, second.values(), second.rows(), second.cols(), optionalVector("mm.2.bias"));
        }
        return out;
    }

    private float[][] linear(float[][] x, String wName, String bName) {
        KAIMmprojCpuModel.Matrix w = model.matrix(wName);
        return KAIVisionCpuPrimitives.gemm(x, w.values(), w.rows(), w.cols(), optionalVector(bName));
    }

    private float[] optionalVector(String name) { return model.hasTensor(name) ? model.vector(name) : null; }

    private static float[][] rows(KAIMmprojCpuModel.Matrix m) {
        float[][] rows = new float[m.rows()][m.cols()];
        for (int r = 0; r < m.rows(); r++) System.arraycopy(m.values(), r * m.cols(), rows[r], 0, m.cols());
        return rows;
    }

    private static int requirePositive(int v, String name) {
        if (v <= 0) throw new IllegalArgumentException("missing/invalid MMProj metadata: " + name + "=" + v);
        return v;
    }
}
