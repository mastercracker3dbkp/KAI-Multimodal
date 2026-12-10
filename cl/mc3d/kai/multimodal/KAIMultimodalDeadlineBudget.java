package cl.mc3d.kai.multimodal;

/** Deadline-first visual work budget without a dependency on the Phoenix console module. */
final class KAIMultimodalDeadlineBudget {
    private KAIMultimodalDeadlineBudget() { }

    static int maxPixels(long deadlineEpochMillis, int configuredMaxPixels, int remainingImages) {
        int configured = configuredMaxPixels > 0 ? configuredMaxPixels : 4 * 1024 * 1024;
        if (deadlineEpochMillis <= 0L || !Boolean.parseBoolean(System.getProperty("kai.execution.deadlineFirst", "true"))) {
            return configured;
        }
        long remaining = Math.max(0L, deadlineEpochMillis - System.currentTimeMillis());
        boolean gpu = Boolean.getBoolean("kai.cuda.production.enabled");
        int images = Math.max(1, remainingImages);
        long reserve = gpu ? 45_000L : 60_000L;
        long visualBudget = Math.max(5_000L, remaining - reserve);
        long perImage = Math.max(2_500L, visualBudget / images);
        int adaptive;
        if (gpu) {
            adaptive = perImage >= 25_000L ? configured
                    : perImage >= 15_000L ? 1_572_864
                    : perImage >= 8_000L ? 786_432 : 393_216;
        } else {
            adaptive = perImage >= 30_000L ? 1_048_576
                    : perImage >= 18_000L ? 786_432
                    : perImage >= 10_000L ? 524_288 : 262_144;
        }
        int result = Math.max(65_536, Math.min(configured, adaptive));
        System.out.println("[KAI-MULTIMODAL-BUDGET] mode=DEADLINE_FIRST remainingMs=" + remaining
                + " gpu=" + gpu + " remainingImages=" + images
                + " configuredMaxPixels=" + configured + " effectiveMaxPixels=" + result);
        return result;
    }
}
