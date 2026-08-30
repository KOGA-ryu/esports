"""Clean chess analysis and descriptive statistics engine."""

from .acquisition import (
    ChessComArchiveAcquisitionReport,
    ChessComArchiveRetrievalReceipt,
    acquire_chesscom_archive,
)
from .availability import (
    ChessComArchiveBindingReport,
    PlayerPregameSnapshot,
    bind_chesscom_archive,
    build_player_pregame_snapshot,
)
from .corpus import CorpusIntakeReport, intake_corpus
from .coverage import CorpusCoverageIndex, build_coverage_index
from .incremental import (
    ChessComIncrementalRunReport,
    ChessComMonthRunResult,
    run_incremental_chesscom,
)
from .models import EventTimeEvidence, GameAnalysis, MoveEvaluation, OpeningResolution
from .openings import opening_corpus_metadata
from .pipeline import AnalysisOptions, analyze_pgn_file
from .repair import CorpusRepairReport, repair_corpus
from .snapshots import PlayerEventStartSnapshot, build_player_event_start_snapshot
from .statistics import summarize_corpus
from .storage import AnalysisStore

__all__ = [
    "AnalysisOptions",
    "AnalysisStore",
    "ChessComArchiveAcquisitionReport",
    "ChessComArchiveBindingReport",
    "ChessComArchiveRetrievalReceipt",
    "ChessComIncrementalRunReport",
    "ChessComMonthRunResult",
    "CorpusCoverageIndex",
    "CorpusIntakeReport",
    "CorpusRepairReport",
    "EventTimeEvidence",
    "GameAnalysis",
    "MoveEvaluation",
    "OpeningResolution",
    "PlayerEventStartSnapshot",
    "PlayerPregameSnapshot",
    "acquire_chesscom_archive",
    "analyze_pgn_file",
    "bind_chesscom_archive",
    "build_coverage_index",
    "build_player_event_start_snapshot",
    "build_player_pregame_snapshot",
    "intake_corpus",
    "opening_corpus_metadata",
    "repair_corpus",
    "run_incremental_chesscom",
    "summarize_corpus",
]
