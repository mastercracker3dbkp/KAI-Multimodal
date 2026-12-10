package cl.mc3d.kai.multimodal;

import cl.mc3d.kai.KAILocalPayloads;
import cl.mc3d.kai.KAILocalResourceClient;
import cl.mc3d.kai.KAILocalResourceRequest;
import cl.mc3d.kai.KAILocalResourceResponse;
import cl.mc3d.kai.KAILocalResourceServer;
import cl.mc3d.kai.KAIModelKey;
import cl.mc3d.kai.KAIModelLease;
import cl.mc3d.kai.KAIModelPlacement;
import cl.mc3d.kai.KAIModelPlacementDecision;
import cl.mc3d.kai.KAIModelResidency;
import cl.mc3d.kai.KAIModelResidencyManager;
import cl.mc3d.kai.KAIModelResidencyState;
import cl.mc3d.kai.KAIModelRetentionMode;
import cl.mc3d.kai.KAIModelRuntimeRegistry;
import cl.mc3d.kai.KAIModelUse;
import cl.mc3d.kai.KAINodeRuntime;
import cl.mc3d.kai.KAIResourceManager;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.UUID;
import java.util.concurrent.locks.ReentrantLock;

/**
 * CPU-authoritative multimodal runtime with the same adaptive node-local
 * residency contract used by the normal shared Llama runtime.
 *
 * <p>Important lifecycle rules:</p>
 * <ul>
 *   <li>CACHED MMProj/vision state is retained only when host RAM admission says
 *       it is safe to cache.</li>
 *   <li>Under low-RAM pressure CACHED is downgraded to TRANSIENT and the owner is
 *       fully evicted immediately after the last inference use is released.</li>
 *   <li>PINNED is never silently downgraded; insufficient cache-safe RAM is an
 *       admission failure, matching KAISharedLlamaRuntime.</li>
 *   <li>Closing a handle does not unload CACHED/PINNED state. The heavyweight
 *       owner is JVM-local and reusable by later handles.</li>
 * </ul>
 */
public final class KAIMultimodalCpuReference implements AutoCloseable {
    private static final ConcurrentHashMap<String, OwnerState> LOCAL_OWNERS = new ConcurrentHashMap<>();
    private static final ConcurrentHashMap<String, Object> LOAD_LOCKS = new ConcurrentHashMap<>();

    private final KAINodeRuntime nodeRuntime;
    private final KAIModelKey residencyKey;
    private final AtomicBoolean closed = new AtomicBoolean(false);
    private volatile KAIModelResidency proxyOwner;
    private volatile RemoteInfo remoteInfo;
    /** Immutable/lightweight metadata retained across transient owner eviction. */
    private volatile RemoteInfo metadataSnapshot;

    public KAIMultimodalCpuReference(Path mmprojPath) {
        if (mmprojPath == null) throw new IllegalArgumentException("mmprojPath is null");
        this.nodeRuntime = KAINodeRuntime.start();
        this.residencyKey = KAIModelKey.of("MMPROJ_GGUF", mmprojPath);
        ensureOwnerOrProxy();
    }

    public String describe() {
        ensureHandleOpen();
        RemoteInfo snapshot = metadataSnapshot;
        if (snapshot != null) {
            KAIModelResidency remote = proxyOwner;
            return snapshot.description() + (remote == null ? "" : " proxyOwner=" + remote.ownerInstanceId());
        }
        OwnerState owner = localOwner();
        if (owner != null) return rememberMetadata(owner).description();
        RemoteInfo info = ensureRemoteInfo();
        KAIModelResidency remote = proxyOwner;
        return info.description() + (remote == null ? "" : " proxyOwner=" + remote.ownerInstanceId());
    }

    public int projectedEmbeddingSize() {
        ensureHandleOpen();
        RemoteInfo snapshot = metadataSnapshot;
        if (snapshot != null) return snapshot.projectionDim();
        OwnerState owner = localOwner();
        return owner != null ? rememberMetadata(owner).projectionDim() : ensureRemoteInfo().projectionDim();
    }

    public int deepstackCount() {
        ensureHandleOpen();
        RemoteInfo snapshot = metadataSnapshot;
        if (snapshot != null) return snapshot.deepstackCount();
        OwnerState owner = localOwner();
        return owner != null ? rememberMetadata(owner).deepstackCount() : ensureRemoteInfo().deepstackCount();
    }

    public boolean qwen3Vl() {
        ensureHandleOpen();
        RemoteInfo snapshot = metadataSnapshot;
        if (snapshot != null) return snapshot.qwen3Vl();
        OwnerState owner = localOwner();
        return owner != null ? rememberMetadata(owner).qwen3Vl() : ensureRemoteInfo().qwen3Vl();
    }

    public String imageBeginToken() { return qwen3Vl() ? "<|vision_start|>" : ""; }
    public String imageEndToken() { return qwen3Vl() ? "<|vision_end|>" : ""; }
    public float[][] encodeImage(Path image) { return encodeImageDetailed(image).embeddings(); }

    public EncodedImage encodeImageDetailed(Path image) {
        ensureHandleOpen();
        if (image == null) throw new IllegalArgumentException("image is null");
        ensureOwnerOrProxy();

        OwnerState owner = localOwner();
        if (owner != null) return owner.encode(image);

        KAILocalResourceResponse response = invoke("mmproj.encode",
                Map.of("image.path", image.toAbsolutePath().normalize().toString()), new byte[0]);
        if (!response.success()) throw new IllegalStateException("MMProj delegated encode failed: " + response.error());
        return new EncodedImage(
                KAILocalPayloads.floatMatrix(response.payload()),
                Integer.parseInt(response.metadata().getOrDefault("gridX", "0")),
                Integer.parseInt(response.metadata().getOrDefault("gridY", "0")),
                Boolean.parseBoolean(response.metadata().getOrDefault("mrope", "false")));
    }

    public List<EncodedImage> encodeImagesDetailed(List<Path> images) {
        return encodeImagesDetailed(images, 0L);
    }

    /**
     * Encodes one multimodal request under the caller's absolute synchronous
     * transaction deadline. A deadline of 0 keeps legacy/unbounded behavior.
     */
    public List<EncodedImage> encodeImagesDetailed(List<Path> images, long deadlineEpochMillis) {
        ensureHandleOpen();
        requireDeadline(deadlineEpochMillis, "MM_BEGIN");
        if (images == null || images.isEmpty()) throw new IllegalArgumentException("images is empty");
        List<Path> normalized = new ArrayList<>(images.size());
        for (Path image : images) {
            if (image == null) throw new IllegalArgumentException("image is null");
            normalized.add(image.toAbsolutePath().normalize());
        }

        // One multimodal request owns one MMProj use scope. This is critical when
        // adaptive host admission downgrades CACHED -> TRANSIENT: all images in
        // the request must be encoded before the transient owner is evicted.
        ensureOwnerOrProxy();
        OwnerState owner = localOwner();
        if (owner != null) return owner.encodeBatch(normalized, deadlineEpochMillis);

        String scopeId = UUID.randomUUID().toString();
        String deadline = Long.toString(deadlineEpochMillis);
        boolean begun = false;
        try {
            KAILocalResourceResponse begin = invoke("mmproj.request.begin",
                    Map.of("scope.id", scopeId, "deadline.epoch.ms", deadline), new byte[0]);
            if (!begin.success()) throw new IllegalStateException("MMProj delegated request begin failed: " + begin.error());
            begun = true;

            List<EncodedImage> out = new ArrayList<>(normalized.size());
            int index = 0;
            for (Path image : normalized) {
                requireDeadline(deadlineEpochMillis, "MM_IMAGE_" + (++index));
                int remainingImages = normalized.size() - index + 1;
                KAILocalResourceResponse response = invoke("mmproj.encode",
                        Map.of("image.path", image.toString(), "scope.id", scopeId,
                                "deadline.epoch.ms", deadline,
                                "images.remaining", Integer.toString(remainingImages)), new byte[0]);
                if (!response.success()) throw new IllegalStateException("MMProj delegated encode failed: " + response.error());
                out.add(new EncodedImage(
                        KAILocalPayloads.floatMatrix(response.payload()),
                        Integer.parseInt(response.metadata().getOrDefault("gridX", "0")),
                        Integer.parseInt(response.metadata().getOrDefault("gridY", "0")),
                        Boolean.parseBoolean(response.metadata().getOrDefault("mrope", "false"))));
            }
            return List.copyOf(out);
        } finally {
            if (begun) {
                try {
                    KAILocalResourceResponse end = invoke("mmproj.request.end",
                            Map.of("scope.id", scopeId, "deadline.epoch.ms", deadline), new byte[0]);
                    if (!end.success()) {
                        System.err.println("[KAI-MULTIMODAL-SHARED] stage=REMOTE_REQUEST_END_FAILED model="
                                + residencyKey.id() + " scope=" + scopeId + " error=" + end.error());
                    }
                } catch (Throwable failure) {
                    System.err.println("[KAI-MULTIMODAL-SHARED] stage=REMOTE_REQUEST_END_FAILED model="
                            + residencyKey.id() + " scope=" + scopeId + " error=" + failure);
                }
            }
        }
    }

    public List<float[][]> encodeImages(List<Path> images) {
        List<EncodedImage> encoded = encodeImagesDetailed(images);
        List<float[][]> out = new ArrayList<>(encoded.size());
        for (EncodedImage image : encoded) out.add(image.embeddings());
        return List.copyOf(out);
    }

    /** Explicit pressure/manual eviction hook, analogous to KAISharedLlamaRuntime.evictIfIdle(). */
    public boolean evictIfIdle() {
        ensureHandleOpen();
        OwnerState local = localOwner();
        if (local != null) return KAIModelRuntimeRegistry.evictLocal(residencyKey.id());
        KAIModelResidency owner = KAIModelResidencyManager.find(residencyKey).orElse(null);
        return owner != null && KAILocalResourceClient.requestEviction(owner);
    }

    private void ensureOwnerOrProxy() {
        OwnerState local = localOwner();
        if (local != null) return;

        Optional<KAIModelResidency> visible = KAIModelResidencyManager.find(residencyKey);
        if (visible.isPresent() && !visible.get().ownedBy(nodeRuntime)) {
            attachRemote(awaitOwner());
            return;
        }

        Object lock = LOAD_LOCKS.computeIfAbsent(residencyKey.id(), ignored -> new Object());
        synchronized (lock) {
            local = localOwner();
            if (local != null) return;

            visible = KAIModelResidencyManager.find(residencyKey);
            if (visible.isPresent() && !visible.get().ownedBy(nodeRuntime)) {
                attachRemote(awaitOwner());
                return;
            }

            KAIModelLease lease = KAIModelResidencyManager.tryAcquire(residencyKey, nodeRuntime).orElse(null);
            if (lease == null) {
                attachRemote(awaitOwner());
                return;
            }

            try {
                OwnerState loaded = OwnerState.load(residencyKey, lease);
                LOCAL_OWNERS.put(residencyKey.id(), loaded);
                rememberMetadata(loaded);
                proxyOwner = null;
                remoteInfo = null;
            } catch (Throwable failure) {
                if (lease.isOpen()) lease.close();
                throw failure instanceof RuntimeException runtime ? runtime
                        : new IllegalStateException("Cannot load multimodal MMProj runtime " + residencyKey.id(), failure);
            }
        }
    }

    private OwnerState localOwner() {
        OwnerState local = LOCAL_OWNERS.get(residencyKey.id());
        if (local == null || !local.ready()) return null;
        return local;
    }

    private void attachRemote(KAIModelResidency owner) {
        proxyOwner = owner;
        remoteInfo = null;
    }

    private RemoteInfo ensureRemoteInfo() {
        ensureOwnerOrProxy();
        RemoteInfo snapshot = metadataSnapshot;
        if (snapshot != null) return snapshot;
        OwnerState local = localOwner();
        if (local != null) return rememberMetadata(local);
        RemoteInfo cached = remoteInfo;
        if (cached != null) { metadataSnapshot = cached; return cached; }
        KAILocalResourceResponse info = invoke("mmproj.info", Map.of(), new byte[0]);
        if (!info.success()) throw new IllegalStateException("MMProj owner info failed: " + info.error());
        RemoteInfo resolved = new RemoteInfo(
                info.metadata().getOrDefault("description", ""),
                Integer.parseInt(info.metadata().getOrDefault("projectionDim", "-1")),
                Integer.parseInt(info.metadata().getOrDefault("deepstackCount", "0")),
                Boolean.parseBoolean(info.metadata().getOrDefault("qwen3vl", "false")));
        remoteInfo = resolved;
        metadataSnapshot = resolved;
        return resolved;
    }

    private RemoteInfo rememberMetadata(OwnerState owner) {
        RemoteInfo snapshot = new RemoteInfo(owner.describe(), owner.projectedEmbeddingSize(),
                owner.deepstackCount(), owner.qwen3Vl());
        metadataSnapshot = snapshot;
        return snapshot;
    }

    private KAIModelResidency awaitOwner() {
        long deadline = System.nanoTime()
                + Math.max(5_000L, Long.getLong("kai.resource.owner.wait.ms", 180_000L)) * 1_000_000L;
        do {
            KAIModelResidency residency = KAIModelResidencyManager.find(residencyKey).orElse(null);
            if (residency != null
                    && (residency.state() == KAIModelResidencyState.CPU_RESIDENT
                    || residency.state() == KAIModelResidencyState.GPU_RESIDENT)
                    && residency.hasLocalEndpoint()) return residency;
            try { Thread.sleep(100L); }
            catch (InterruptedException interrupted) { Thread.currentThread().interrupt(); break; }
        } while (System.nanoTime() < deadline);
        throw new IllegalStateException("MMProj owner did not become ready: " + residencyKey.id());
    }

    private KAILocalResourceResponse invoke(String operation, Map<String, String> metadata, byte[] payload) {
        KAIModelResidency current = KAIModelResidencyManager.find(residencyKey).orElse(null);
        if (current == null || current.ownedBy(nodeRuntime)) {
            // A transient remote owner may have disappeared between requests. Re-resolve
            // ownership; this can legitimately make this JVM the next local owner.
            proxyOwner = null;
            remoteInfo = null;
            ensureOwnerOrProxy();
            OwnerState local = localOwner();
            if (local != null) {
                return local.handleLocal(KAILocalResourceRequest.of(
                        residencyKey.id(), operation, metadata, payload));
            }
            current = proxyOwner;
        } else {
            proxyOwner = current;
        }
        return KAILocalResourceClient.invoke(current,
                KAILocalResourceRequest.of(residencyKey.id(), operation, metadata, payload));
    }

    private static void requireDeadline(long deadlineEpochMillis, String phase) {
        if (deadlineEpochMillis > 0L && System.currentTimeMillis() >= deadlineEpochMillis) {
            throw new IllegalStateException("KAI_SYNC_TRANSACTION_DEADLINE_EXCEEDED phase=" + phase
                    + " deadlineEpochMillis=" + deadlineEpochMillis);
        }
    }

    private static int parseInt(String value, int fallback) {
        try { return Integer.parseInt(value == null ? "" : value.trim()); }
        catch (Exception ignored) { return fallback; }
    }

    private static long parseLong(String value, long fallback) {
        try { return value == null || value.isBlank() ? fallback : Long.parseLong(value.trim()); }
        catch (Exception ignored) { return fallback; }
    }

    private void ensureHandleOpen() {
        if (closed.get()) throw new IllegalStateException("KAIMultimodalCpuReference handle is closed");
    }

    /**
     * Handle close follows retention semantics: CACHED/PINNED remain reusable;
     * TRANSIENT is removed once idle. This matches KAISharedLlamaRuntime.
     */
    @Override public void close() {
        if (!closed.compareAndSet(false, true)) return;
        KAIModelResidency residency = KAIModelResidencyManager.find(residencyKey).orElse(null);
        KAIModelRetentionMode retention = residency == null
                ? KAIModelRetentionMode.CACHED : residency.retentionMode();
        boolean evicted = false;
        if (retention == KAIModelRetentionMode.TRANSIENT
                && residency != null && residency.ownedBy(nodeRuntime) && residency.canEvict()) {
            evicted = KAIModelRuntimeRegistry.evictLocal(residencyKey.id());
        }
        System.out.println("[KAI-MULTIMODAL-SHARED] stage=HANDLE_CLOSE model=" + residencyKey.id()
                + " retention=" + retention + " transientEvicted=" + evicted);
    }

    public record EncodedImage(float[][] embeddings, int decoderGridX, int decoderGridY, boolean mrope) {
        public EncodedImage {
            if (embeddings == null || embeddings.length == 0) throw new IllegalArgumentException("empty encoded image");
            if (mrope && (decoderGridX <= 0 || decoderGridY <= 0
                    || embeddings.length != Math.multiplyExact(decoderGridX, decoderGridY))) {
                throw new IllegalArgumentException("invalid M-RoPE image grid");
            }
        }
    }

    private record RemoteInfo(String description, int projectionDim, int deepstackCount, boolean qwen3Vl) { }

    /** JVM-local heavyweight owner. */
    private static final class OwnerState {
        private final KAIModelKey key;
        private final KAIModelLease lease;
        private final KAIMmprojCpuModel mmproj;
        private final KAIClipVisionEncoderCpu clipVision;
        private final KAIQwen3VLVisionEncoderCpu qwen3Vision;
        private final KAILocalResourceServer server;
        private final KAIModelRuntimeRegistry.Registration registration;
        private final ReentrantLock inferenceLock = new ReentrantLock(true);
        private final ConcurrentHashMap<String, KAIModelUse> requestUses = new ConcurrentHashMap<>();
        private final AtomicBoolean unloaded = new AtomicBoolean(false);

        private OwnerState(KAIModelKey key, KAIModelLease lease, KAIMmprojCpuModel mmproj,
                KAIClipVisionEncoderCpu clipVision, KAIQwen3VLVisionEncoderCpu qwen3Vision,
                KAILocalResourceServer server, KAIModelRuntimeRegistry.Registration registration) {
            this.key = key;
            this.lease = lease;
            this.mmproj = mmproj;
            this.clipVision = clipVision;
            this.qwen3Vision = qwen3Vision;
            this.server = server;
            this.registration = registration;
        }

        static OwnerState load(KAIModelKey key, KAIModelLease lease) {
            KAIMmprojCpuModel mmproj = null;
            KAILocalResourceServer server = null;
            KAIModelRuntimeRegistry.Registration registration = null;
            try {
                KAIResourceManager.HostExecutionAdmission hostAdmission =
                        KAIResourceManager.admitHostForExecution(
                                key,
                                Math.max(0L, key.size()),
                                lease.retentionMode(),
                                lease.evictable() && !lease.pinned());
                if (hostAdmission.effectiveRetention() != lease.retentionMode()) {
                    lease.configurePressureRetention(hostAdmission.effectiveRetention(), hostAdmission.reason());
                }

                // MMProj/vision remains CPU-authoritative in this iteration. CUDA
                // vision kernels may be used internally, but resource placement is
                // not promoted to GPU_RESIDENT until a later certified placement step.
                KAIModelPlacementDecision placement = new KAIModelPlacementDecision(
                        KAIModelPlacement.CPU, 0, "", Math.max(0L, key.size()),
                        0, 0, 0, 0, 0, "MMPROJ_CPU_REFERENCE");
                lease.markPlacement(placement);

                System.out.println("[KAI-MULTIMODAL-SHARED] stage=LOAD_BEGIN model=" + key.id()
                        + " retention=" + lease.retentionMode()
                        + " fullPageInAllowed=" + hostAdmission.fullPageInAllowed()
                        + " admissionReason=" + hostAdmission.reason()
                        + " path=" + key.path());

                mmproj = KAIMmprojCpuModel.load(key.path());
                KAIQwen3VLVisionEncoderCpu qwen = mmproj.isQwen3Vl()
                        ? new KAIQwen3VLVisionEncoderCpu(mmproj) : null;
                KAIClipVisionEncoderCpu clip = qwen == null ? new KAIClipVisionEncoderCpu(mmproj) : null;

                final KAIMmprojCpuModel ownerModel = mmproj;
                final KAIClipVisionEncoderCpu ownerClip = clip;
                final KAIQwen3VLVisionEncoderCpu ownerQwen = qwen;
                final OwnerState[] holder = new OwnerState[1];

                server = KAILocalResourceServer.start(lease, request -> {
                    OwnerState owner = holder[0];
                    if (owner == null) {
                        return KAILocalResourceResponse.error(request, "MMPROJ_OWNER_INITIALIZING",
                                lease.runtime().instanceId(), lease.runtime().runtimeId(), 0L);
                    }
                    return owner.handleLocal(request);
                });

                final KAILocalResourceServer ownerServer = server;
                registration = KAIModelRuntimeRegistry.register(lease, () -> {
                    OwnerState owner = holder[0];
                    if (owner != null) owner.unloadResources();
                    else {
                        try { ownerServer.close(); } catch (Throwable ignored) { }
                        try { ownerModel.close(); } catch (Throwable ignored) { }
                    }
                });

                OwnerState owner = new OwnerState(key, lease, mmproj, ownerClip, ownerQwen, server, registration);
                holder[0] = owner;
                lease.markState(KAIModelResidencyState.CPU_RESIDENT);
                System.out.println("[KAI-MULTIMODAL-SHARED] stage=READY model=" + key.id()
                        + " retention=" + lease.retentionMode()
                        + " endpoint=127.0.0.1:" + server.port()
                        + " qwen3vl=" + owner.qwen3Vl());
                return owner;
            } catch (Throwable failure) {
                if (registration != null) try { registration.close(); } catch (Throwable ignored) { }
                if (server != null) try { server.close(); } catch (Throwable ignored) { }
                if (mmproj != null) try { mmproj.close(); } catch (Throwable ignored) { }
                if (lease.isOpen()) try { lease.markState(KAIModelResidencyState.FAILED); } catch (Throwable ignored) { }
                throw failure instanceof RuntimeException runtime ? runtime
                        : new IllegalStateException("Cannot load MMProj owner " + key.id(), failure);
            }
        }

        boolean ready() {
            return !unloaded.get() && lease.isOpen()
                    && (lease.state() == KAIModelResidencyState.CPU_RESIDENT
                    || lease.state() == KAIModelResidencyState.GPU_RESIDENT);
        }

        String describe() { return mmproj.describe(); }
        int deepstackCount() { return mmproj.deepstackCount(); }
        boolean qwen3Vl() { return mmproj.isQwen3Vl(); }

        int projectedEmbeddingSize() {
            int d = mmproj.projectionDim();
            if (d > 0) return d;
            if (mmproj.hasTensor("mm.2.weight")) return mmproj.matrix("mm.2.weight").rows();
            if (mmproj.hasTensor("mm.0.weight")) return mmproj.matrix("mm.0.weight").rows();
            return mmproj.visionEmbedding();
        }

        EncodedImage encode(Path image) {
            inferenceLock.lock();
            try (KAIModelUse ignored = lease.beginTask()) {
                return encodeLocal(image);
            } finally {
                inferenceLock.unlock();
                evictAfterTransientUse("POST_INFERENCE_TRANSIENT_EVICT");
            }
        }

        List<EncodedImage> encodeBatch(List<Path> images) {
            return encodeBatch(images, 0L);
        }

        List<EncodedImage> encodeBatch(List<Path> images, long deadlineEpochMillis) {
            inferenceLock.lock();
            try (KAIModelUse ignored = lease.beginTask()) {
                List<EncodedImage> out = new ArrayList<>(images.size());
                int index = 0;
                for (Path image : images) {
                    requireDeadline(deadlineEpochMillis, "MM_OWNER_IMAGE_" + (++index));
                    int remainingImages = images.size() - index + 1;
                    out.add(encodeLocal(image, deadlineEpochMillis, remainingImages));
                }
                return List.copyOf(out);
            } finally {
                inferenceLock.unlock();
                evictAfterTransientUse("POST_MULTIMODAL_REQUEST_TRANSIENT_EVICT");
            }
        }

        private EncodedImage encodeLocal(Path image) {
            return encodeLocal(image, 0L, 1);
        }

        private EncodedImage encodeLocal(Path image, long deadlineEpochMillis, int remainingImages) {
            if (qwen3Vision != null) {
                int maxPixels = KAIMultimodalDeadlineBudget.maxPixels(
                        deadlineEpochMillis, mmproj.imageMaxPixels(), remainingImages);
                KAIQwen3VLVisionEncoderCpu.Encoded encoded = qwen3Vision.encodeDetailed(image, maxPixels);
                return new EncodedImage(encoded.embeddings(), encoded.decoderGridX(), encoded.decoderGridY(), true);
            }
            return new EncodedImage(clipVision.encode(image), 0, 0, false);
        }

        private KAILocalResourceResponse handleLocal(KAILocalResourceRequest request) {
            long started = System.nanoTime();
            if ("mmproj.info".equals(request.operation())) return infoResponse(request);
            if ("mmproj.request.begin".equals(request.operation())) {
                String scopeId = request.meta("scope.id", "").trim();
                if (scopeId.isEmpty()) return KAILocalResourceResponse.error(request, "MISSING_SCOPE_ID",
                        lease.runtime().instanceId(), lease.runtime().runtimeId(), System.nanoTime() - started);
                KAIModelUse use = lease.beginTask();
                KAIModelUse prior = requestUses.putIfAbsent(scopeId, use);
                if (prior != null) use.close();
                System.out.println("[KAI-MULTIMODAL-SHARED] stage=REQUEST_BEGIN model=" + key.id()
                        + " scope=" + scopeId + " activeRequests=" + requestUses.size());
                return KAILocalResourceResponse.ok(request, Map.of("scope.id", scopeId), new byte[0],
                        lease.runtime().instanceId(), lease.runtime().runtimeId(), System.nanoTime() - started);
            }
            if ("mmproj.request.end".equals(request.operation())) {
                String scopeId = request.meta("scope.id", "").trim();
                KAIModelUse use = requestUses.remove(scopeId);
                if (use == null) return KAILocalResourceResponse.error(request, "UNKNOWN_SCOPE_ID:" + scopeId,
                        lease.runtime().instanceId(), lease.runtime().runtimeId(), System.nanoTime() - started);
                try { use.close(); }
                finally {
                    System.out.println("[KAI-MULTIMODAL-SHARED] stage=REQUEST_END model=" + key.id()
                            + " scope=" + scopeId + " activeRequests=" + requestUses.size());
                    if (lease.retentionMode() == KAIModelRetentionMode.TRANSIENT) scheduleTransientEviction();
                }
                return KAILocalResourceResponse.ok(request, Map.of("scope.id", scopeId), new byte[0],
                        lease.runtime().instanceId(), lease.runtime().runtimeId(), System.nanoTime() - started);
            }
            if ("mmproj.encode".equals(request.operation())) {
                long deadlineEpochMillis = parseLong(request.meta("deadline.epoch.ms", "0"), 0L);
                requireDeadline(deadlineEpochMillis, "MM_REMOTE_ENCODE");
                Path image = Path.of(request.meta("image.path", "")).toAbsolutePath().normalize();
                String scopeId = request.meta("scope.id", "").trim();
                if (!scopeId.isEmpty() && !requestUses.containsKey(scopeId)) {
                    return KAILocalResourceResponse.error(request, "UNKNOWN_SCOPE_ID:" + scopeId,
                            lease.runtime().instanceId(), lease.runtime().runtimeId(), System.nanoTime() - started);
                }
                boolean scoped = !scopeId.isEmpty();
                int remainingImages = parseInt(request.meta("images.remaining", "1"), 1);
                inferenceLock.lock();
                try {
                    EncodedImage encoded = encodeLocal(image, deadlineEpochMillis, remainingImages);
                    KAILocalResourceResponse response = KAILocalResourceResponse.ok(request,
                            Map.of("gridX", Integer.toString(encoded.decoderGridX()),
                                    "gridY", Integer.toString(encoded.decoderGridY()),
                                    "mrope", Boolean.toString(encoded.mrope())),
                            KAILocalPayloads.floatMatrix(encoded.embeddings()),
                            lease.runtime().instanceId(), lease.runtime().runtimeId(), System.nanoTime() - started);
                    if (!scoped && lease.retentionMode() == KAIModelRetentionMode.TRANSIENT) scheduleTransientEviction();
                    return response;
                } finally {
                    inferenceLock.unlock();
                }
            }
            return KAILocalResourceResponse.error(request, "UNSUPPORTED_OPERATION:" + request.operation(),
                    lease.runtime().instanceId(), lease.runtime().runtimeId(), System.nanoTime() - started);
        }

        private KAILocalResourceResponse infoResponse(KAILocalResourceRequest request) {
            long started = System.nanoTime();
            Map<String, String> metadata = Map.of(
                    "description", describe(),
                    "projectionDim", Integer.toString(projectedEmbeddingSize()),
                    "deepstackCount", Integer.toString(deepstackCount()),
                    "qwen3vl", Boolean.toString(qwen3Vl()),
                    "retention", lease.retentionMode().name());
            if (request == null) {
                return new KAILocalResourceResponse("local-info", true, metadata, new byte[0], "",
                        lease.runtime().instanceId(), lease.runtime().runtimeId(), System.nanoTime() - started);
            }
            return KAILocalResourceResponse.ok(request, metadata, new byte[0],
                    lease.runtime().instanceId(), lease.runtime().runtimeId(), System.nanoTime() - started);
        }

        private void evictAfterTransientUse(String stage) {
            if (lease.retentionMode() != KAIModelRetentionMode.TRANSIENT || !lease.canEvict()) return;
            try {
                boolean evicted = KAIModelRuntimeRegistry.evictLocal(key.id());
                System.out.println("[KAI-MULTIMODAL-SHARED] stage=" + stage
                        + " model=" + key.id() + " evicted=" + evicted);
            } catch (Throwable failure) {
                System.err.println("[KAI-MULTIMODAL-SHARED] stage=" + stage + "_FAILED"
                        + " model=" + key.id() + " error=" + failure);
            }
        }

        /** Remote server owns beginRemoteTask(); evict as soon as that scope is released. */
        private void scheduleTransientEviction() {
            if (lease.retentionMode() != KAIModelRetentionMode.TRANSIENT) return;
            Thread cleanup = new Thread(() -> {
                long deadline = System.nanoTime() + 5_000_000_000L;
                while (lease.isOpen() && System.nanoTime() < deadline) {
                    if (lease.canEvict()) {
                        evictAfterTransientUse("POST_REMOTE_INFERENCE_TRANSIENT_EVICT");
                        return;
                    }
                    try { Thread.sleep(5L); }
                    catch (InterruptedException interrupted) { Thread.currentThread().interrupt(); return; }
                }
            }, "KAI-Mmproj-Transient-Evict-" + key.id().substring(0, Math.min(8, key.id().length())));
            cleanup.setDaemon(true);
            cleanup.start();
        }

        void unloadResources() {
            if (!unloaded.compareAndSet(false, true)) return;
            LOCAL_OWNERS.remove(key.id(), this);
            inferenceLock.lock();
            try {
                for (KAIModelUse use : requestUses.values()) {
                    try { use.close(); } catch (Throwable ignored) { }
                }
                requestUses.clear();
                try { server.close(); } catch (Throwable ignored) { }
                try { mmproj.close(); } catch (Throwable ignored) { }
                System.out.println("[KAI-MULTIMODAL-SHARED] stage=UNLOADED model=" + key.id());
            } finally {
                inferenceLock.unlock();
            }
        }
    }
}
