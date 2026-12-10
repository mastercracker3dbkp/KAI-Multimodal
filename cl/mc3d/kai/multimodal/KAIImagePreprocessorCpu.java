package cl.mc3d.kai.multimodal;

import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import javax.imageio.ImageIO;

/** CPU reference image decode/preprocess. No native image dependency. */
public final class KAIImagePreprocessorCpu {
    private KAIImagePreprocessorCpu() { }

    public static KAIImageTensor decodeFixed(Path path, int targetWidth, int targetHeight, float[] mean, float[] std) {
        BufferedImage source = decode(path);
        if (targetWidth <= 0 || targetHeight <= 0) throw new IllegalArgumentException("invalid target image size");
        validateNorm(mean, std);
        double scale = Math.max((double) targetWidth / source.getWidth(), (double) targetHeight / source.getHeight());
        int scaledW = Math.max(targetWidth, (int) Math.round(source.getWidth() * scale));
        int scaledH = Math.max(targetHeight, (int) Math.round(source.getHeight() * scale));
        BufferedImage scaled = resize(source, scaledW, scaledH);
        int x0 = Math.max(0, (scaledW - targetWidth) / 2);
        int y0 = Math.max(0, (scaledH - targetHeight) / 2);
        BufferedImage crop = new BufferedImage(targetWidth, targetHeight, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = crop.createGraphics();
        try { g.drawImage(scaled, 0, 0, targetWidth, targetHeight, x0, y0, x0 + targetWidth, y0 + targetHeight, null); }
        finally { g.dispose(); }
        return normalize(crop, mean, std);
    }

    /**
     * Qwen-VL smart resize: patch*merge divisibility, bounded pixel area and
     * aspect ratio preservation. Mirrors the dynamic-size policy used by the
     * llama.cpp mtmd Qwen family; no center crop is performed.
     */
    public static KAIImageTensor decodeQwenDynamic(
            Path path, int patch, int merge, int minPixels, int maxPixels,
            float[] mean, float[] std) {
        BufferedImage source = decode(path);
        validateNorm(mean, std);
        int factor = Math.multiplyExact(patch, merge);
        if (factor <= 0) throw new IllegalArgumentException("invalid qwen patch/merge factor");
        if (minPixels <= 0) minPixels = Math.multiplyExact(factor, factor) * 8;
        if (maxPixels <= 0) maxPixels = 4 * 1024 * 1024;
        int h = source.getHeight(), w = source.getWidth();
        double ratio = (double) Math.max(h, w) / Math.max(1, Math.min(h, w));
        if (ratio > 200.0) throw new IllegalArgumentException("Qwen image aspect ratio > 200: " + ratio);
        int targetH = Math.max(factor, (int) Math.round((double) h / factor) * factor);
        int targetW = Math.max(factor, (int) Math.round((double) w / factor) * factor);
        long area = (long) targetH * targetW;
        if (area > maxPixels) {
            double beta = Math.sqrt((double) h * w / maxPixels);
            targetH = Math.max(factor, (int) Math.floor(h / beta / factor) * factor);
            targetW = Math.max(factor, (int) Math.floor(w / beta / factor) * factor);
        } else if (area < minPixels) {
            double beta = Math.sqrt((double) minPixels / ((double) h * w));
            targetH = Math.max(factor, (int) Math.ceil(h * beta / factor) * factor);
            targetW = Math.max(factor, (int) Math.ceil(w * beta / factor) * factor);
        }
        return normalize(resize(source, targetW, targetH), mean, std);
    }

    private static BufferedImage decode(Path path) {
        if (path == null || !Files.isRegularFile(path)) throw new IllegalArgumentException("image file not found: " + path);
        try {
            BufferedImage source = ImageIO.read(path.toFile());
            if (source == null) throw new IllegalArgumentException("unsupported/corrupt image: " + path);
            return source;
        } catch (IOException ex) { throw new IllegalStateException("unable to decode image: " + path, ex); }
    }

    private static BufferedImage resize(BufferedImage source, int w, int h) {
        BufferedImage scaled = new BufferedImage(w, h, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = scaled.createGraphics();
        try {
            g.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BICUBIC);
            g.setRenderingHint(RenderingHints.KEY_RENDERING, RenderingHints.VALUE_RENDER_QUALITY);
            g.drawImage(source, 0, 0, w, h, null);
        } finally { g.dispose(); }
        return scaled;
    }

    private static KAIImageTensor normalize(BufferedImage image, float[] mean, float[] std) {
        int w = image.getWidth(), h = image.getHeight(), plane = w * h;
        float[] chw = new float[3 * plane];
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            int rgb = image.getRGB(x, y), i = y * w + x;
            chw[i] = ((((rgb >>> 16) & 0xff) / 255.0f) - mean[0]) / std[0];
            chw[plane + i] = ((((rgb >>> 8) & 0xff) / 255.0f) - mean[1]) / std[1];
            chw[2 * plane + i] = (((rgb & 0xff) / 255.0f) - mean[2]) / std[2];
        }
        return new KAIImageTensor(w, h, 3, chw);
    }

    private static void validateNorm(float[] mean, float[] std) {
        if (mean == null || std == null || mean.length != 3 || std.length != 3) throw new IllegalArgumentException("image mean/std must have 3 channels");
        for (float v : std) if (!(v > 0.0f) || !Float.isFinite(v)) throw new IllegalArgumentException("image std must be finite and > 0");
    }
}
