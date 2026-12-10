package cl.mc3d.kai.multimodal;

import cl.mc3d.kai.llama.KAIChatTemplateEngine;
import cl.mc3d.kai.llama.KAILlamaBatch;
import cl.mc3d.kai.llama.KAILlamaModel;
import cl.mc3d.kai.llama.KAILlamaRuntime;
import cl.mc3d.kai.llama.KAILlamaVocab;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/**
 * V6.32.2 direct text+image prompt composer.
 *
 * <p>This is intentionally below Planner and CSF. It accepts one ordered user
 * prompt split around image locations, optionally applies the GGUF chat
 * template, encodes every image through the resident MMProj/vision runtime and
 * returns a decoder-ready embedding batch. The Engine remains the authority for
 * token embeddings, DeepStack width and Qwen M-RoPE positions.</p>
 */
public final class KAIMultimodalPromptComposer {
    private static final String SENTINEL_PREFIX = "@@KAI_MEDIA_";
    private static final String SENTINEL_SUFFIX = "@@";

    private KAIMultimodalPromptComposer() { }

    /** Ordered prompt: textSegments.size() must equal imagePaths.size()+1. */
    public static ComposedPrompt compose(
            KAILlamaRuntime llama,
            KAILlamaModel model,
            KAIMultimodalCpuReference multimodal,
            List<String> textSegments,
            List<Path> imagePaths,
            boolean applyChatTemplate,
            int startPosition,
            int sequenceId) {
        Objects.requireNonNull(llama, "llama");
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(multimodal, "multimodal");
        Objects.requireNonNull(textSegments, "textSegments");
        Objects.requireNonNull(imagePaths, "imagePaths");
        if (textSegments.size() != imagePaths.size() + 1) {
            throw new IllegalArgumentException("textSegments must contain imagePaths.size()+1 entries");
        }
        if (startPosition < 0) throw new IllegalArgumentException("startPosition < 0");

        List<String> safeText = new ArrayList<>(textSegments.size());
        for (String segment : textSegments) safeText.add(segment == null ? "" : segment);

        // Build a single logical user prompt before applying the chat template.
        // Sentinels are never sent to the tokenizer: after template application
        // they are split out and replaced by real image embeddings.
        StringBuilder raw = new StringBuilder();
        for (int i = 0; i < imagePaths.size(); i++) {
            raw.append(safeText.get(i));
            raw.append(multimodal.imageBeginToken());
            raw.append(sentinel(i));
            raw.append(multimodal.imageEndToken());
        }
        raw.append(safeText.get(safeText.size() - 1));

        String formatted = raw.toString();
        String templateKind = "NONE";
        boolean templateApplied = false;
        if (applyChatTemplate) {
            KAIChatTemplateEngine.AppliedPrompt applied =
                    KAIChatTemplateEngine.formatUserPrompt(model, formatted, true);
            formatted = applied.formattedPrompt();
            templateKind = applied.templateKind();
            templateApplied = applied.templateApplied();
        }

        List<String> formattedSegments = splitSentinels(formatted, imagePaths.size());
        KAILlamaVocab vocab = llama.modelGetVocab(model);
        List<int[]> tokenSegments = new ArrayList<>(formattedSegments.size());
        int textTokens = 0;
        for (int i = 0; i < formattedSegments.size(); i++) {
            // addSpecial belongs only to the beginning of the complete prompt;
            // parseSpecial remains true so vision_start/vision_end and chat
            // template tokens resolve through the GGUF vocabulary.
            int[] tokens = llama.tokenize(vocab, formattedSegments.get(i), i == 0, true);
            tokenSegments.add(tokens);
            textTokens = Math.addExact(textTokens, tokens.length);
        }

        List<KAIMultimodalCpuReference.EncodedImage> encoded = multimodal.encodeImagesDetailed(imagePaths);
        int visualTokens = 0;
        for (KAIMultimodalCpuReference.EncodedImage image : encoded) {
            visualTokens = Math.addExact(visualTokens, image.embeddings().length);
        }

        KAILlamaBatch batch = KAIMultimodalEmbeddingBatch.mixed(
                model, tokenSegments, encoded, startPosition, sequenceId);
        return new ComposedPrompt(batch, textTokens, visualTokens,
                Math.addExact(textTokens, visualTokens),
                formatted, templateKind, templateApplied,
                multimodal.qwen3Vl(), List.copyOf(encoded));
    }

    /** Convenience form for one image inserted between prefix and suffix text. */
    public static ComposedPrompt composeOneImage(
            KAILlamaRuntime llama,
            KAILlamaModel model,
            KAIMultimodalCpuReference multimodal,
            String beforeImage,
            Path image,
            String afterImage,
            boolean applyChatTemplate,
            int startPosition,
            int sequenceId) {
        return compose(llama, model, multimodal,
                List.of(beforeImage == null ? "" : beforeImage,
                        afterImage == null ? "" : afterImage),
                List.of(Objects.requireNonNull(image, "image")),
                applyChatTemplate, startPosition, sequenceId);
    }

    private static String sentinel(int index) {
        return SENTINEL_PREFIX + index + SENTINEL_SUFFIX;
    }

    private static List<String> splitSentinels(String formatted, int mediaCount) {
        List<String> out = new ArrayList<>(mediaCount + 1);
        int cursor = 0;
        for (int i = 0; i < mediaCount; i++) {
            String marker = sentinel(i);
            int at = formatted.indexOf(marker, cursor);
            if (at < 0) {
                throw new IllegalStateException("chat template removed/reordered multimodal marker " + i);
            }
            out.add(formatted.substring(cursor, at));
            cursor = at + marker.length();
        }
        // Reject duplicated/reordered sentinel material rather than silently
        // producing a text/media ordering different from the user's task.
        if (formatted.indexOf(SENTINEL_PREFIX, cursor) >= 0) {
            throw new IllegalStateException("unexpected extra multimodal marker after template application");
        }
        out.add(formatted.substring(cursor));
        return List.copyOf(out);
    }

    public record ComposedPrompt(
            KAILlamaBatch batch,
            int textTokens,
            int visualTokens,
            int physicalPrefillEntries,
            String formattedPrompt,
            String templateKind,
            boolean templateApplied,
            boolean qwen3Vl,
            List<KAIMultimodalCpuReference.EncodedImage> images) {
        public ComposedPrompt {
            Objects.requireNonNull(batch, "batch");
            Objects.requireNonNull(formattedPrompt, "formattedPrompt");
            Objects.requireNonNull(templateKind, "templateKind");
            images = List.copyOf(images);
            if (textTokens < 0 || visualTokens <= 0 || physicalPrefillEntries <= 0) {
                throw new IllegalArgumentException("invalid multimodal prompt accounting");
            }
            if (batch.tokenCount() != physicalPrefillEntries) {
                throw new IllegalArgumentException("batch/prefill entry count mismatch");
            }
        }
    }
}
