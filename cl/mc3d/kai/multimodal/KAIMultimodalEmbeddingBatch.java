package cl.mc3d.kai.multimodal;

import cl.mc3d.kai.llama.KAILlamaBatch;
import cl.mc3d.kai.llama.KAILlamaEmbeddingComposer;
import cl.mc3d.kai.llama.KAILlamaModel;
import java.util.ArrayList;
import java.util.List;

/**
 * Bridges projected visual embeddings into KAI's decoder embedding-batch API.
 *
 * <p>V6.32.2 closes the mixed text/media composition path by delegating to the
 * Engine-owned {@link KAILlamaEmbeddingComposer}. That composer is the single
 * authority for decoder width, Qwen3-VL DeepStack padding and M-RoPE logical
 * positions. Multimodal therefore does not duplicate decoder positioning
 * rules.</p>
 */
public final class KAIMultimodalEmbeddingBatch {
    private KAIMultimodalEmbeddingBatch() { }

    public static KAILlamaBatch imageOnly(float[][] embeddings, int startPosition, int sequenceId) {
        if (embeddings == null || embeddings.length == 0 || startPosition < 0) {
            throw new IllegalArgumentException("empty image embedding sequence");
        }
        int width = embeddings[0].length;
        if (width <= 0) throw new IllegalArgumentException("empty embedding width");
        KAILlamaBatch batch = new KAILlamaBatch(embeddings.length, width, 1);
        for (int i = 0; i < embeddings.length; i++) {
            if (embeddings[i] == null || embeddings[i].length != width) {
                throw new IllegalArgumentException("non-uniform image embedding width");
            }
            batch.addEmbedding(embeddings[i], startPosition + i, sequenceId, i == embeddings.length - 1);
        }
        return batch;
    }

    public static KAILlamaBatch imagesOnly(List<float[][]> images, int startPosition, int sequenceId) {
        if (images == null || images.isEmpty()) throw new IllegalArgumentException("images is empty");
        int total = 0;
        int width = -1;
        for (float[][] image : images) {
            if (image == null || image.length == 0) throw new IllegalArgumentException("empty image embedding block");
            if (width < 0) width = image[0].length;
            for (float[] row : image) {
                if (row == null || row.length != width) throw new IllegalArgumentException("embedding width mismatch");
                total++;
            }
        }
        KAILlamaBatch batch = new KAILlamaBatch(total, width, 1);
        int p = startPosition;
        int emitted = 0;
        for (float[][] image : images) for (float[] row : image) {
            emitted++;
            batch.addEmbedding(row, p++, sequenceId, emitted == total);
        }
        return batch;
    }

    /**
     * Composes already-tokenized text segments with detailed media blocks.
     * textSegments must contain {@code images.size()+1} entries: text before
     * image 0, text between images, and text after the final image.
     */
    public static KAILlamaBatch mixed(
            KAILlamaModel model,
            List<int[]> textSegments,
            List<KAIMultimodalCpuReference.EncodedImage> images,
            int startPosition,
            int sequenceId) {
        if (model == null) throw new IllegalArgumentException("model is null");
        if (textSegments == null) throw new IllegalArgumentException("textSegments is null");
        if (images == null) throw new IllegalArgumentException("images is null");
        if (textSegments.size() != images.size() + 1) {
            throw new IllegalArgumentException("textSegments must contain images.size()+1 entries");
        }

        List<float[][]> media = new ArrayList<>(images.size());
        List<int[]> grids = new ArrayList<>(images.size());
        for (KAIMultimodalCpuReference.EncodedImage image : images) {
            if (image == null) throw new IllegalArgumentException("image entry is null");
            media.add(image.embeddings());
            grids.add(image.mrope() ? new int[] { image.decoderGridX(), image.decoderGridY() } : null);
        }
        return KAILlamaEmbeddingComposer.compose(
                model, List.copyOf(textSegments), List.copyOf(media), grids,
                startPosition, sequenceId);
    }
}
