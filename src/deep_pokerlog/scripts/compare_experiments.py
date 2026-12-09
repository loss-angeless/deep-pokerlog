"""Run the configured comparison and generate its figures."""

from deep_pokerlog.data.dataset import PROJECT_ROOT


def run_analysis(config):
    from deep_pokerlog.analysis.comparison import run_comparison
    from deep_pokerlog.analysis.visualization import generate_comparison_plots

    outputs = config["outputs"]
    output_dir = PROJECT_ROOT / outputs["dir"] / outputs["experiment_name"]

    print(f"Analyzing saved experiments in: {output_dir}")

    results = run_comparison(output_dir)
    plots = generate_comparison_plots(output_dir)

    print("\n=== ANALYSIS COMPLETED ===")
    print(f"Results directory: {results['output_dir']}")

    print("\n=== AGGREGATED RESULTS ===")
    print(results["aggregated"].to_string(index=False))

    print("\n=== STATISTICAL ANALYSIS ===")
    print(results["statistics"].to_string(index=False))

    print("\n=== GENERATED PLOTS ===")
    for name, path in plots.items():
        print(f"{name}: {path}")

    slides_dir = config.get("analysis", {}).get("slide_figures_dir")
    if slides_dir:
        from deep_pokerlog.analysis.slide_figures import export_slide_figures

        figures = export_slide_figures(
            output_dir,
            PROJECT_ROOT / slides_dir,
            fractions=config["training"]["fractions"],
            seed=config["project"]["seed"],
        )
        print("\n=== SLIDE FIGURES ===")
        for name, path in figures.items():
            print(f"{name}: {path}")


