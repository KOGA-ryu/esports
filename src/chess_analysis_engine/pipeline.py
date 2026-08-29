from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .engine import EnginePolicy, analyze_with_stockfish
from .models import GameAnalysis
from .pgn import analyze_mechanics, read_pgn_file


@dataclass(frozen=True, slots=True)
class AnalysisOptions:
    stockfish_path: Path | None = None
    engine_policy: EnginePolicy = EnginePolicy()


def analyze_pgn_file(
    path: Path,
    *,
    options: AnalysisOptions = AnalysisOptions(),
) -> tuple[GameAnalysis, ...]:
    parsed_games = read_pgn_file(path)
    output = []
    for parsed in parsed_games:
        mechanical = analyze_mechanics(parsed)
        if options.stockfish_path is None:
            output.append(mechanical)
        else:
            output.append(
                analyze_with_stockfish(
                    parsed,
                    mechanical,
                    stockfish_path=options.stockfish_path,
                    policy=options.engine_policy,
                )
            )
    return tuple(output)
