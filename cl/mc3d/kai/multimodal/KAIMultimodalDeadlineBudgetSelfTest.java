package cl.mc3d.kai.multimodal;

public final class KAIMultimodalDeadlineBudgetSelfTest {
    public static void main(String[] args) {
        System.setProperty("kai.execution.deadlineFirst", "true");
        System.setProperty("kai.cuda.production.enabled", "false");
        long d = System.currentTimeMillis() + 120_000L;
        int cpu = KAIMultimodalDeadlineBudget.maxPixels(d, 4 * 1024 * 1024, 2);
        if (cpu <= 0 || cpu > 4 * 1024 * 1024) throw new AssertionError("invalid CPU budget " + cpu);
        System.setProperty("kai.cuda.production.enabled", "true");
        int gpu = KAIMultimodalDeadlineBudget.maxPixels(d, 4 * 1024 * 1024, 2);
        if (gpu < cpu) throw new AssertionError("GPU budget must not be smaller than CPU budget");
        System.out.println("[KAI-MULTIMODAL-BUDGET-SELFTEST] PASS v6.32.8 gpuPixels=" + gpu + " cpuPixels=" + cpu);
    }
}
