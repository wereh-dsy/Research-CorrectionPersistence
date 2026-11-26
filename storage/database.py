
import sqlite3
from pathlib import Path


# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Default database location
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "experiment.db"


def get_connection(db_path=None):

    path = Path(db_path) if db_path else DEFAULT_DB_PATH

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    connection = sqlite3.connect(str(path))

    connection.row_factory = sqlite3.Row

    connection.execute("PRAGMA foreign_keys = ON")

    return connection


def initialize_database(db_path=None):

    connection = get_connection(db_path)

    try:
        connection.executescript("""

        CREATE TABLE IF NOT EXISTS snapshots (

            snapshot_id TEXT PRIMARY KEY,

            scenario_id TEXT NOT NULL,

            stage TEXT NOT NULL,

            parent_snapshot_id TEXT,

            state_json TEXT NOT NULL,

            created_at TEXT NOT NULL,

            FOREIGN KEY (parent_snapshot_id)
                REFERENCES snapshots(snapshot_id)
        );


        CREATE INDEX IF NOT EXISTS idx_snapshots_scenario

        ON snapshots(scenario_id);


        CREATE TABLE IF NOT EXISTS operations (

            operation_id TEXT PRIMARY KEY,

            operation_type TEXT NOT NULL,

            target_ids_json TEXT NOT NULL,

            evidence_ids_json TEXT NOT NULL,

            summary TEXT NOT NULL,

            before_snapshot_id TEXT NOT NULL,

            after_snapshot_id TEXT NOT NULL,

            created_at TEXT NOT NULL,

            FOREIGN KEY (before_snapshot_id)
                REFERENCES snapshots(snapshot_id),

            FOREIGN KEY (after_snapshot_id)
                REFERENCES snapshots(snapshot_id)
        );


        CREATE TRIGGER IF NOT EXISTS prevent_snapshot_update

        BEFORE UPDATE ON snapshots

        BEGIN
            SELECT RAISE(ABORT, 'Snapshots are immutable');
        END;


        CREATE TRIGGER IF NOT EXISTS prevent_snapshot_delete

        BEFORE DELETE ON snapshots

        BEGIN
            SELECT RAISE(ABORT, 'Snapshots are immutable');
        END;


        CREATE TRIGGER IF NOT EXISTS prevent_operation_update

        BEFORE UPDATE ON operations

        BEGIN
            SELECT RAISE(ABORT, 'Operations are immutable');
        END;


        CREATE TRIGGER IF NOT EXISTS prevent_operation_delete

        BEFORE DELETE ON operations

        BEGIN
            SELECT RAISE(ABORT, 'Operations are immutable');
        END;

                
        -- =============================================
        -- Experiment Runs
        -- =============================================
        
        CREATE TABLE IF NOT EXISTS experiment_runs (
        
            run_id TEXT PRIMARY KEY,
        
            scenario_id TEXT NOT NULL,
        
            condition_name TEXT NOT NULL,
        
            provider TEXT NOT NULL,
        
            model TEXT NOT NULL,
        
            parameters_json TEXT NOT NULL,
        
            started_at TEXT NOT NULL,
        
            finished_at TEXT,
        
            status TEXT NOT NULL
        );
        
        
        CREATE INDEX IF NOT EXISTS idx_runs_scenario
        
        ON experiment_runs(scenario_id);
        
        
        -- =============================================
        -- LLM Calls
        -- =============================================
        
        CREATE TABLE IF NOT EXISTS llm_calls (
        
            call_id TEXT PRIMARY KEY,
        
            run_id TEXT NOT NULL,
        
            purpose TEXT NOT NULL,
        
            provider TEXT NOT NULL,
        
            model TEXT NOT NULL,
        
            temperature REAL,
        
            max_tokens INTEGER,
        
            system_prompt TEXT NOT NULL,
        
            user_prompt TEXT NOT NULL,
        
            raw_response TEXT,
        
            input_tokens INTEGER,
        
            output_tokens INTEGER,
        
            latency_ms REAL,
        
            created_at TEXT NOT NULL,
        
            error TEXT,
        
            FOREIGN KEY (run_id)
                REFERENCES experiment_runs(run_id)
        );
        
        
        CREATE INDEX IF NOT EXISTS idx_calls_run
        
        ON llm_calls(run_id);
        
        
        CREATE INDEX IF NOT EXISTS idx_calls_purpose
        
        ON llm_calls(purpose);

        """)

        connection.commit()

    finally:
        connection.close()
