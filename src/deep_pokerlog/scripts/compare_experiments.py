from pathlib import Path

from deep_pokerlog.analysis.comparison import run_comparison
from deep_pokerlog.analysis.visualization import generate_comparison_plots


def main(output_dir=None):
    if output_dir is None:
        output_dir = Path("outputs/comparison_v1")

    print("Starting experiment comparison...\n")

    # Run statistical comparison
    results = run_comparison(output_dir)

    # Generate plots
    plots = generate_comparison_plots(output_dir)

    # Print aggregated results
    print("\n=== AGGREGATED RESULTS ===")
    print(results["aggregated"].to_string(index=False))

    # Print statistical analysis
    print("\n=== STATISTICAL ANALYSIS ===")
    print(results["statistics"].to_string(index=False))

    # Print generated files
    print("\n=== GENERATED PLOTS ===")
    for name, path in plots.items():
        print(f"{name}: {path}")

    print(f"\nAll results saved in: {output_dir / 'results'}")

    return results, plots


if __name__ == "__main__":
    main()