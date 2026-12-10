package cl.mc3d.kai.multimodal;

import cl.mc3d.kai.llama.KAIBasicGGUFLoader;
import cl.mc3d.kai.llama.KAIGGUFModelData;
import cl.mc3d.kai.llama.KAIGGUFTensor;
import cl.mc3d.kai.llama.KAILlamaLoadMode;
import cl.mc3d.kai.llama.KAITensorType;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.lang.ref.SoftReference;
import java.util.concurrent.ConcurrentHashMap;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * V6.32.0 CPU authority for MMProj GGUF loading/inspection and float tensor
 * materialization. CPU remains the permanent functional authority; a future
 * GPU vision path must certify against these values before promotion.
 */
public final class KAIMmprojCpuModel implements AutoCloseable {
    private final KAIGGUFModelData gguf;
    // V6.32.0: small vectors stay resident; large decoded matrices/tensors are
    // soft-cached so repeated images avoid F16/BF16 decoding while the JVM can
    // reclaim them under heap pressure.
    private static final int LARGE_CACHE_ENTRIES = Math.max(0, Integer.getInteger("kai.vision.cpu.weightCacheEntries", 4));
    private final ConcurrentHashMap<String, float[]> vectorCache = new ConcurrentHashMap<>();
    private final Map<String, SoftReference<Matrix>> matrixCache = new LinkedHashMap<>(8, 0.75f, true);
    private final Map<String, SoftReference<float[]>> tensorFloatCache = new LinkedHashMap<>(8, 0.75f, true);

    private KAIMmprojCpuModel(KAIGGUFModelData gguf) { this.gguf = gguf; }

    public static KAIMmprojCpuModel load(Path path) {
        return new KAIMmprojCpuModel(new KAIBasicGGUFLoader().load(path, KAILlamaLoadMode.MMAP));
    }

    public Path path() { return gguf.path(); }
    public String name() { return gguf.name(); }
    public String architecture() { return gguf.architecture(); }
    public int tensorCount() { return gguf.tensorCount(); }
    public boolean hasTensor(String name) { return gguf.hasTensor(name); }
    public KAIGGUFTensor tensor(String name) { return gguf.tensor(name); }

    public List<String> tensorNames() {
        ArrayList<String> out = new ArrayList<>(gguf.tensorCount());
        for (KAIGGUFTensor t : gguf.tensors()) out.add(t.name());
        return List.copyOf(out);
    }

    public String firstTensor(String... candidates) {
        if (candidates == null) return null;
        for (String candidate : candidates) if (candidate != null && hasTensor(candidate)) return candidate;
        return null;
    }

    public String projectorType() {
        String value = string("clip.projector_type", null);
        if (value == null) value = string("clip.vision.projector_type", null);
        return value == null ? "unknown" : value;
    }

    public boolean isQwen3Vl() { return "qwen3vl_merger".equalsIgnoreCase(projectorType()); }
    public int imageSize() { return integer("clip.vision.image_size", -1); }
    public int imageMinPixels() { return integer("clip.vision.image_min_pixels", -1); }
    public int imageMaxPixels() { return integer("clip.vision.image_max_pixels", -1); }
    public int patchSize() { return integer("clip.vision.patch_size", -1); }
    public int spatialMergeSize() { return integer("clip.vision.spatial_merge_size", 2); }
    public int visionEmbedding() { return integer("clip.vision.embedding_length", -1); }
    public int projectionDim() { return integer("clip.vision.projection_dim", -1); }
    public int headCount() { return integer("clip.vision.attention.head_count", -1); }
    public int blockCount() { return integer("clip.vision.block_count", -1); }
    public int feedForwardLength() { return integer("clip.vision.feed_forward_length", -1); }
    public float layerNormEpsilon() { return number("clip.vision.attention.layer_norm_epsilon", 1.0e-5f); }
    public int featureLayer() { return integer("clip.vision.feature_layer", -2); }
    public boolean useGelu() { return bool("clip.vision.use_gelu", false) || bool("clip.use_gelu", false); }

    public boolean[] deepstackLayers() {
        Object v = gguf.metadata("clip.vision.is_deepstack_layers");
        if (!(v instanceof Object[] arr)) return new boolean[blockCount() > 0 ? blockCount() : 0];
        boolean[] out = new boolean[arr.length];
        for (int i = 0; i < arr.length; i++) {
            Object x = arr[i];
            out[i] = x instanceof Boolean b ? b : (x instanceof Number n && n.intValue() != 0);
        }
        return out;
    }

    public int deepstackCount() {
        int count = 0;
        boolean[] declared = deepstackLayers();
        for (boolean b : declared) if (b) count++;
        if (count != 0) return count;
        // Older/current converters may be encountered without the metadata
        // array. Tensor names are an exact, non-heuristic fallback.
        for (int i = 0; i < blockCount(); i++) if (hasTensor("v.deepstack." + i + ".norm.weight")) count++;
        return count;
    }

    public boolean isDeepstackLayer(int layer) {
        boolean[] declared = deepstackLayers();
        if (layer >= 0 && layer < declared.length && declared[layer]) return true;
        return hasTensor("v.deepstack." + layer + ".norm.weight");
    }

    public float[] imageMean() {
        return floatArray("clip.vision.image_mean", new float[]{0.48145466f, 0.4578275f, 0.40821073f});
    }
    public float[] imageStd() {
        return floatArray("clip.vision.image_std", new float[]{0.26862954f, 0.26130258f, 0.27577711f});
    }

    public String describe() {
        return String.format(Locale.ROOT,
                "name=%s projector=%s image=%d patch=%d merge=%d minPixels=%d maxPixels=%d visionEmbd=%d projection=%d heads=%d blocks=%d deepstack=%d ffn=%d eps=%.9g tensors=%d",
                name(), projectorType(), imageSize(), patchSize(), spatialMergeSize(), imageMinPixels(), imageMaxPixels(),
                visionEmbedding(), projectionDim(), headCount(), blockCount(), deepstackCount(), feedForwardLength(),
                layerNormEpsilon(), tensorCount());
    }

    public Matrix matrix(String name) {
        if (LARGE_CACHE_ENTRIES > 0) {
            synchronized (matrixCache) {
                SoftReference<Matrix> ref = matrixCache.get(name);
                Matrix cached = ref == null ? null : ref.get();
                if (cached != null) return cached;
                if (ref != null) matrixCache.remove(name);
            }
        }
        KAIGGUFTensor t = tensor(name);
        if (t.dimensions() != 2) throw new IllegalArgumentException("expected 2D tensor: " + name);
        int cols = Math.toIntExact(t.dimension(0));
        int rows = Math.toIntExact(t.dimension(1));
        Matrix decoded = new Matrix(name, rows, cols, floats(t));
        if (LARGE_CACHE_ENTRIES > 0) cacheMatrix(name, decoded);
        return decoded;
    }

    public Matrix matrixAny(String... names) {
        String n = firstTensor(names);
        if (n == null) throw new IllegalArgumentException("none of the GGUF tensors were found: " + java.util.Arrays.toString(names));
        return matrix(n);
    }

    public float[] vector(String name) {
        float[] cached = vectorCache.get(name);
        if (cached != null) return cached;
        KAIGGUFTensor t = tensor(name);
        if (t.dimensions() != 1) throw new IllegalArgumentException("expected 1D tensor: " + name);
        float[] decoded = floats(t);
        float[] prior = vectorCache.putIfAbsent(name, decoded);
        return prior == null ? decoded : prior;
    }

    public float[] optionalVector(String... names) {
        String n = firstTensor(names);
        return n == null ? null : vector(n);
    }

    public float[] tensorFloats(String name) {
        if (LARGE_CACHE_ENTRIES > 0) {
            synchronized (tensorFloatCache) {
                SoftReference<float[]> ref = tensorFloatCache.get(name);
                float[] cached = ref == null ? null : ref.get();
                if (cached != null) return cached;
                if (ref != null) tensorFloatCache.remove(name);
            }
        }
        float[] decoded = floats(tensor(name));
        if (LARGE_CACHE_ENTRIES > 0) cacheTensor(name, decoded);
        return decoded;
    }

    public long[] shape(String name) {
        KAIGGUFTensor t = tensor(name);
        long[] s = new long[t.dimensions()];
        for (int i = 0; i < s.length; i++) s[i] = t.dimension(i);
        return s;
    }


    public int largeWeightCacheEntries() { return LARGE_CACHE_ENTRIES; }

    private void cacheMatrix(String name, Matrix value) {
        synchronized (matrixCache) {
            matrixCache.put(name, new SoftReference<>(value));
            while (matrixCache.size() > LARGE_CACHE_ENTRIES) {
                String first = matrixCache.keySet().iterator().next();
                matrixCache.remove(first);
            }
        }
    }

    private void cacheTensor(String name, float[] value) {
        synchronized (tensorFloatCache) {
            tensorFloatCache.put(name, new SoftReference<>(value));
            while (tensorFloatCache.size() > LARGE_CACHE_ENTRIES) {
                String first = tensorFloatCache.keySet().iterator().next();
                tensorFloatCache.remove(first);
            }
        }
    }

    private float[] floats(KAIGGUFTensor t) {
        long elementsLong = 1L;
        for (int i = 0; i < t.dimensions(); i++) elementsLong = Math.multiplyExact(elementsLong, t.dimension(i));
        int elements = Math.toIntExact(elementsLong);
        ByteBuffer b = gguf.tensorData(t).order(ByteOrder.LITTLE_ENDIAN);
        float[] out = new float[elements];
        if (t.type() == KAITensorType.F32) {
            for (int i = 0; i < elements; i++) out[i] = b.getFloat(i * 4);
        } else if (t.type() == KAITensorType.F16) {
            for (int i = 0; i < elements; i++) out[i] = halfToFloat(b.getShort(i * 2));
        } else if (t.type() == KAITensorType.BF16) {
            for (int i = 0; i < elements; i++) out[i] = Float.intBitsToFloat((b.getShort(i * 2) & 0xffff) << 16);
        } else {
            throw new UnsupportedOperationException(
                    "V6.32.0 CPU vision reference supports F32/F16/BF16 tensor materialization; tensor="
                    + t.name() + " type=" + t.type());
        }
        return out;
    }

    private static float halfToFloat(short h0) {
        int h = h0 & 0xffff;
        int sign = (h & 0x8000) << 16;
        int exp = (h >>> 10) & 0x1f;
        int mant = h & 0x03ff;
        int bits;
        if (exp == 0) {
            if (mant == 0) return Float.intBitsToFloat(sign);
            int e = -14;
            while ((mant & 0x0400) == 0) { mant <<= 1; e--; }
            mant &= 0x03ff;
            bits = sign | ((e + 127) << 23) | (mant << 13);
        } else if (exp == 31) bits = sign | 0x7f800000 | (mant << 13);
        else bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
        return Float.intBitsToFloat(bits);
    }

    private int integer(String key, int def) { return gguf.metadataInt(key, def); }
    private float number(String key, float def) { return gguf.metadataFloat(key, def); }
    private boolean bool(String key, boolean def) { return gguf.metadataBoolean(key, def); }
    private String string(String key, String def) { String v = gguf.metadataString(key); return v == null ? def : v; }

    private float[] floatArray(String key, float[] def) {
        Object value = gguf.metadata(key);
        if (!(value instanceof Object[] arr) || arr.length != 3) return def.clone();
        float[] out = new float[3];
        for (int i = 0; i < 3; i++) {
            if (!(arr[i] instanceof Number n)) return def.clone();
            out[i] = n.floatValue();
        }
        return out;
    }

    @Override public void close() {
        vectorCache.clear();
        synchronized (matrixCache) { matrixCache.clear(); }
        synchronized (tensorFloatCache) { tensorFloatCache.clear(); }
        gguf.close();
    }

    public record Matrix(String name, int rows, int cols, float[] values) {
        public Matrix {
            if (rows <= 0 || cols <= 0 || values == null || values.length != Math.multiplyExact(rows, cols)) {
                throw new IllegalArgumentException("invalid matrix " + name);
            }
        }
    }
}
