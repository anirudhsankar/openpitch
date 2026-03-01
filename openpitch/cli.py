"""
OpenPitch CLI — Command-line interface for football match analysis.
"""

import click
from rich.console import Console
from rich.panel import Panel

from openpitch import __version__

console = Console()


@click.group()
@click.version_option(version=__version__, prog_name="openpitch")
def main():
    """⚽ OpenPitch — AI-powered football match analysis for grassroots football."""
    pass


@main.command()
@click.option("--source", "-s", required=True, help="Video file path or URL to analyze")
@click.option("--output", "-o", default="results/", help="Output directory for results")
@click.option("--config", "-c", default=None, help="Path to YAML config file")
@click.option("--model", "-m", default="yolov8s", help="Detection model: yolov8n | yolov8s | yolov8m")
@click.option("--device", "-d", default="cuda:0", help="Processing device: cuda:0 | cpu")
@click.option("--fps", default=15, help="Frames per second to process")
@click.option("--no-llm", is_flag=True, help="Skip LLM analysis, only run CV pipeline")
def analyze(source, output, config, model, device, fps, no_llm):
    """Analyze a football match video (file or URL)."""
    console.print(
        Panel.fit(
            f"[bold green]⚽ OpenPitch v{__version__}[/bold green]\n"
            f"[dim]Open-source AI match analysis[/dim]",
            border_style="green",
        )
    )
    console.print(f"\n📹 Source: [cyan]{source}[/cyan]")
    console.print(f"📂 Output: [cyan]{output}[/cyan]")
    console.print(f"🧠 Model: [cyan]{model}[/cyan]")
    console.print(f"⚡ Device: [cyan]{device}[/cyan]")
    console.print(f"🎬 FPS: [cyan]{fps}[/cyan]")
    console.print()

    from openpitch.core.pipeline import AnalysisPipeline

    pipeline = AnalysisPipeline(
        source=source,
        output_dir=output,
        config_path=config,
        model_name=model,
        device=device,
        target_fps=fps,
        enable_llm=not no_llm,
    )
    pipeline.run()


@main.command()
@click.option("--config", "-c", required=True, help="Path to multi-camera YAML config")
@click.option("--device", "-d", default="cuda:0", help="Processing device")
def live(config, device):
    """Start live multi-camera match analysis."""
    console.print(
        Panel.fit(
            f"[bold green]⚽ OpenPitch Live v{__version__}[/bold green]\n"
            f"[dim]Real-time multi-camera analysis[/dim]",
            border_style="green",
        )
    )
    console.print(f"\n⚙️  Config: [cyan]{config}[/cyan]")
    console.print(f"⚡ Device: [cyan]{device}[/cyan]")
    console.print("\n[yellow]⚠️  Live mode is under development. Coming in v0.3.0[/yellow]")


@main.command()
@click.option("--source", "-s", required=True, help="Video file path for calibration")
@click.option("--output", "-o", default="configs/calibration.yaml", help="Output calibration file")
def calibrate(source, output):
    """Calibrate camera for pitch homography mapping."""
    console.print(
        Panel.fit(
            f"[bold blue]📐 OpenPitch Calibration[/bold blue]",
            border_style="blue",
        )
    )
    console.print(f"\n📹 Source: [cyan]{source}[/cyan]")
    console.print(f"📂 Output: [cyan]{output}[/cyan]")
    console.print("\n[yellow]⚠️  Calibration tool is under development. Coming in v0.2.0[/yellow]")


if __name__ == "__main__":
    main()
