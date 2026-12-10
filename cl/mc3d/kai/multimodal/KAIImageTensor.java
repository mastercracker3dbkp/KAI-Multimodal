package cl.mc3d.kai.multimodal;

import java.util.Objects;

/** Immutable normalized RGB tensor in CHW layout. */
public record KAIImageTensor(int width, int height, int channels, float[] data) {
    public KAIImageTensor {
        if (width <= 0 || height <= 0 || channels <= 0) {
            throw new IllegalArgumentException("invalid image tensor shape");
        }
        Objects.requireNonNull(data, "data");
        if (data.length != Math.multiplyExact(Math.multiplyExact(width, height), channels)) {
            throw new IllegalArgumentException("image tensor data length does not match shape");
        }
        data = data.clone();
    }

    @Override public float[] data() { return data.clone(); }
    float[] dataInternal() { return data; }
}
