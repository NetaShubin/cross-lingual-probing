from config import ExperimentConfig
from train_runs import run_all_training_and_eval
from head_deltas import compute_head_deltas
from linear_probes import run_all_probes
from plot_results import generate_all_plots

if __name__ == "__main__":
    cfg = ExperimentConfig()

    # 1. Train W0 -> W_EN, W_EN->RU, W_RU and evaluate parser accuracy
    bundle = run_all_training_and_eval(cfg)

    # 2. Compute per-head cosine deltas and candidate heads
    deltas = compute_head_deltas(
        w0_path=bundle["checkpoints"]["w0"],
        wen_path=bundle["checkpoints"]["w_en"],
        wen_ru_path=bundle["checkpoints"]["w_en_to_ru"],
        wru_path=bundle["checkpoints"]["w_ru"],
        z_threshold=cfg.candidate_z_threshold,
    )

    # 3. Run per-head linear probes (EN role; RU case & role)
    probes = run_all_probes(bundle, cfg)
    
    # 4. Generate summary plots and heatmaps
    generate_all_plots(
        results=bundle["results"],
        deltas=deltas,
        probes=probes,
        out_dir=f"{cfg.output_dir}/plots",
        z_threshold=cfg.candidate_z_threshold,
    )