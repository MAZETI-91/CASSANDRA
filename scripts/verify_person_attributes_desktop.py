"""Live check that everything told about a person is kept, in the real desktop app.

Uses the driver of ``verify_m56_social_identity_desktop``: ``desktop.main`` in its own OS
process, the production model on llama.cpp CUDA, and a throwaway SQLite database. Never
opens ``data/cassandra.db``.

    python scripts/verify_person_attributes_desktop.py --out <folder>

Every scenario runs twice: once to tell, and once more after the app was closed.
    at_once    name, common name, nickname, and relationship in one message
    in_steps   the same in three messages, then more about the same person
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for folder in (PROJECT_ROOT, PROJECT_ROOT / "scripts"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import verify_m56_social_identity_desktop as live  # noqa: E402

AT_ONCE = (
    "Aku punya pacar namanya Cinta Dina Puspita, orang-orang biasa manggil dia Cinta, "
    "tapi aku punya panggilan kesayangan khusus dia yaitu Cici."
)
IN_STEPS = (
    "Aku punya pacar namanya Cinta Dina Puspita.",
    "Orang-orang biasa memanggilnya Cinta.",
    "Aku punya panggilan khusus buat dia, Cici.",
)
EVENT = "Kemarin Cici sempat salah paham sama aku soal jadwal ketemu di kampus, aku agak kepikiran."
TABLES = {
    "memory_people": (
        "person_id, canonical_name, preferred_reference, aliases_json, relationship_to_user, "
        "relationship_status, relevant_context_json, alias_provenance_json, status, created_at"
    ),
    "relationship_records": (
        "relationship_type, verification_status, source, known_person_id, valid_from, valid_until"
    ),
    "memory_episodes": "episode_id, topic, summary, status",
    "memory_episode_people": "episode_id, person_id",
}


def dump(d: live.Driver) -> dict[str, list[list[Any]]]:
    return {t: [list(r) for r in d.query(f"SELECT {columns} FROM {t} ORDER BY 1")] for t, columns in TABLES.items()}


def check_attributes(d: live.Driver, when: str) -> None:
    from dataclasses import asdict

    from continual_learning.person_registry import PersonRegistry

    manager = d.sessions._manager
    people = manager.longitudinal.list_people(status="active")
    d.check(f"{when}: one person", len(people) == 1, [p.canonical_name for p in people])
    got = asdict(PersonRegistry(manager).attributes(people[0]))
    for name, wanted in {
        "canonical_name": "Cinta Dina Puspita",
        "aliases": ("Cinta",),
        "owner_given_nickname": "Cici",
        "preferred_name_for_owner": "Cici",
        "relationship_type": "PARTNER",
        "relationship_target": "DEVICE_OWNER",
        "verification_status": "OWNER_CONFIRMED",
        "relationship_source": "OWNER_STATEMENT",
        "nickname_source": "OWNER_STATEMENT",
    }.items():
        value = tuple(got[name]) if isinstance(wanted, tuple) else got[name]
        d.check(f"{when}: {name} = {wanted}", value == wanted, value)


def check_window(d: live.Driver, when: str, stories: int) -> live.Step:
    """Open the memory window with the mouse and read the people tab."""
    from desktop.ui.memory_dialog import MemoryManagementDialog

    yield from d.click(d.panel._memory_button)
    yield from d.until(lambda: d.dialog(MemoryManagementDialog), "memory dialog", 10)
    window = d.dialog(MemoryManagementDialog)
    window._tabs.setCurrentIndex(1)
    yield from d.pause(0.3)
    table = window._people_table
    rows = [[table.item(r, c).text() for c in range(table.columnCount())] for r in range(table.rowCount())]
    d.check(f"{when}: the window lists one person", len(rows) == 1, rows)
    d.check(
        f"{when}: the columns are right",
        rows[0][:4] == ["Cinta Dina Puspita", "Cici", "Cinta", "Pasangan / Pacar"]
        and "OWNER_CONFIRMED" in rows[0][4]
        and rows[0][5] == f"{stories} cerita",
        rows,
    )
    table.selectRow(0)
    yield from d.pause(0.3)
    d.check(f"{when}: the details open", "SIAPA DIA" in window._people_inspector.toPlainText())
    d.shot("people_tab", window)
    yield from d.close_dialog(window)


def asks_for_known_names(reply: str) -> bool:
    import re

    return re.search(
        r"(?:dipanggil|panggilan\w*|manggil\w*|nama\w*)[^.!?]*\b(?:apa|siapa)\b[^.!]*\?|(?:siapa|apa)\s+(?:nama|panggilan)[^.!]*\?",
        reply,
        re.IGNORECASE,
    ) is not None


def misspelled(d: live.Driver) -> list[str]:
    """Words in the replies that look like one of her names but are not."""
    import re

    replies = " ".join(t["reply"] for t in d.turns)
    names = {"Cinta", "Cici", "Dina", "Puspita"}
    return [w for w in re.findall(r"\b(?:Cin|Cic|Pus|Din)\w*", replies) if w not in names]


def keep(d: live.Driver) -> None:
    (d.out / f"{d.db_path.stem}_before_restart.json").write_text(
        json.dumps(dump(d), ensure_ascii=False, indent=2), encoding="utf-8"
    )


def at_once(d: live.Driver) -> live.Step:
    yield from live.wait_for_app(d)
    yield from d.say("Halo, namaku Aris")
    reply, context = yield from d.say(AT_ONCE)
    d.check("the model knows what the message says", all(f'"{n}"' in context for n in ("Cinta Dina Puspita", "Cinta", "Cici")))
    d.check("no question about names", not asks_for_known_names(reply), reply)
    d.check("the reply uses the nickname", "Cici" in reply, reply)
    d.shot("told_at_once")
    check_attributes(d, "after the message")
    yield from check_window(d, "after the message", 0)
    d.check("no story was made up", d.query("SELECT COUNT(*) FROM memory_episodes") == [(0,)])
    reply, _ = yield from d.say(AT_ONCE)
    d.check("the same message again, no question about names", not asks_for_known_names(reply), reply)
    check_attributes(d, "told twice")
    keep(d)
    d.check("her names are spelled right", not misspelled(d), misspelled(d))
    d.check("no turn failed", not d.failed_turns, d.failed_turns)


def in_steps(d: live.Driver) -> live.Step:
    yield from live.wait_for_app(d)
    yield from d.say("Halo, namaku Aris")
    for message in IN_STEPS:
        reply, _ = yield from d.say(message)
    d.check("no question about names after the last one", not asks_for_known_names(reply), reply)
    d.shot("told_in_steps")
    check_attributes(d, "after three messages")
    yield from d.say("Cinta itu orangnya pemalu, dan dia suka kopi susu.")
    yield from d.say("Cinta Dina Puspita kuliah di UGM jurusan Psikologi.")
    check_attributes(d, "after more about her")
    yield from d.say(EVENT)
    check_attributes(d, "after a story")
    yield from check_window(d, "after a story", 1)
    keep(d)
    d.check("her names are spelled right", not misspelled(d), misspelled(d))
    d.check("no turn failed", not d.failed_turns, d.failed_turns)


def reopened(d: live.Driver) -> live.Step:
    yield from live.wait_for_app(d)
    before = json.loads((d.out / f"{d.db_path.stem}_before_restart.json").read_text(encoding="utf-8"))
    after = dump(d)
    (d.out / f"{d.db_path.stem}_after_restart.json").write_text(
        json.dumps(after, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    d.check("SQLite holds the same after the restart", after == before, after)
    d.check("the conversation is empty", d.panel.get_history() == [])
    check_attributes(d, "after the restart")
    yield from check_window(d, "after the restart", len(after["memory_episode_people"]))
    reply, _ = yield from d.say("Kamu masih ingat nama lengkap pacarku?")
    d.check("the full name is remembered", "Cinta Dina Puspita" in reply, reply)
    reply, _ = yield from d.say("Orang-orang manggil dia apa, dan aku manggil dia apa?")
    others, _, own = reply.partition("kamu")
    d.check("others say Cinta, the owner says Cici", "Cinta" in others and "Cici" not in others and "Cici" in own, reply)
    d.check("her names are spelled right", not misspelled(d), misspelled(d))
    replies = " ".join(t["reply"] for t in d.turns)
    d.check("nobody claims that she prefers a name", "dia lebih suka dipanggil" not in replies, replies)
    if after["memory_episodes"]:
        reply, context = yield from d.say("Enaknya aku beliin Cici minuman apa ya?")
        d.check("a fact about her reaches the model", "kopi susu" in context, reply)
    d.shot("after_restart")
    check_attributes(d, "after questions")
    d.check("integrity_check", d.query("PRAGMA integrity_check") == [("ok",)])
    d.check("foreign_key_check", d.query("PRAGMA foreign_key_check") == [])
    models = {getattr(r, "model_id", None) for r in d.results if r.used_model}
    d.check("every reply came from the production model", len(models) == 1 and "4b" in str(models).lower(), models)
    d.check("no turn failed", not d.failed_turns, d.failed_turns)


live.PHASES.update(
    {"at_once": at_once, "at_once_reopened": reopened, "in_steps": in_steps, "in_steps_reopened": reopened}
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=None, help="Folder for reports and screenshots.")
    parser.add_argument("--phase", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--db", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.phase:
        return live.run_phase(args.phase, args.db, args.out)

    out = (args.out or Path(tempfile.mkdtemp(prefix="cassandra_person_"))).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if list(out.glob("*.db")):
        parser.error(f"{out} already holds a database; use an empty folder.")
    status = 0
    for phase, name in (
        ("at_once", "at_once"), ("at_once_reopened", "at_once"), ("in_steps", "in_steps"), ("in_steps_reopened", "in_steps")
    ):
        code = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--phase", phase, "--db", str(out / f"{name}.db"), "--out", str(out)],
            cwd=PROJECT_ROOT,
            stdin=subprocess.DEVNULL,
            check=False,
        ).returncode
        report = json.loads((out / f"{phase}.json").read_text(encoding="utf-8"))
        failed = [c["check"] for c in report["checks"] if not c["ok"]]
        print(f"== {phase}: exit {code}, {len(report['checks']) - len(failed)} passed, {len(failed)} failed")
        status |= int(bool(code or failed or report["error"]))
    print(f"Reports and screenshots: {out}")
    return status


if __name__ == "__main__":
    sys.exit(main())
