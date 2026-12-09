"""RelationshipStore: editable JSON authority with a derived SQLite graph index."""
import json

from lnab.catalog import connect
from lnab.storage import data_hash
from lnab.translation.evidence import visible


class RelationshipStore:
    def __init__(self, series):
        self.series = series
        self.path = series / "graph/relations.db"

    def sync(self, characters, relations):
        digest = data_hash([characters, relations])
        with connect(self.path) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS graph_meta (key TEXT PRIMARY KEY, value TEXT);
                CREATE TABLE IF NOT EXISTS nodes (
                    id TEXT PRIMARY KEY, payload TEXT NOT NULL, active INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS edges (
                    id TEXT PRIMARY KEY, from_id TEXT NOT NULL, to_id TEXT NOT NULL,
                    payload TEXT NOT NULL, active INTEGER NOT NULL);
            """)
            row = db.execute("SELECT value FROM graph_meta WHERE key='snapshot'").fetchone()
            if row and row["value"] == digest:
                return
            # Retain historical rows; JSON remains authoritative for current membership.
            db.execute("UPDATE nodes SET active=0")
            db.execute("UPDATE edges SET active=0")
            for card in characters:
                db.execute("""INSERT INTO nodes VALUES (?,?,1) ON CONFLICT(id)
                              DO UPDATE SET payload=excluded.payload,active=1""",
                           (card["id"], json.dumps(card, ensure_ascii=False)))
            for edge in relations:
                db.execute("""INSERT INTO edges VALUES (?,?,?,?,1) ON CONFLICT(id) DO UPDATE SET
                              from_id=excluded.from_id,to_id=excluded.to_id,
                              payload=excluded.payload,active=1""",
                           (edge["id"], edge["from_id"], edge["to_id"], json.dumps(edge, ensure_ascii=False)))
            db.execute("""INSERT INTO graph_meta VALUES ('snapshot',?)
                          ON CONFLICT(key) DO UPDATE SET value=excluded.value""", (digest,))

    def visible_edges(self, index, target, *, book, volume):
        if not self.path.exists():
            return []
        with connect(self.path) as db:
            rows = [json.loads(row["payload"]) for row in db.execute("SELECT payload FROM edges WHERE active=1")]
        return [row for row in rows if visible(row, index, target, book=book, volume=volume)]
