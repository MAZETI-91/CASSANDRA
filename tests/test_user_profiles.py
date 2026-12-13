"""Memory ownership, isolation, migration, and identity grounding.

Uses temporary databases and synthetic people. Never touches ``data/cassandra.db``.
"""

from __future__ import annotations

import ast
import re
import shutil
import sqlite3
from pathlib import Path
from typing import Any, Iterator

import pytest

from continual_learning.experience_store import ExperienceStore, ValidationError
from continual_learning.memory.memory_extractor import MemoryExtractor
from continual_learning.memory.memory_manager import (
    CURRENT_MEMORY_SCHEMA_VERSION,
    MemoryCandidate,
    MemoryManager,
    MemoryPolicyRejectedError,
    verify_database_integrity,
)
from continual_learning.memory.memory_retriever import MemoryRetriever
from continual_learning.memory.personal_fact_resolver import PersonalFactResolver
from continual_learning.user_profiles import (
    _PERSON_COLUMNS,
    _SOCIAL_COLUMNS,
    ALL_OWNED_TABLE_NAMES,
    GUEST_PROFILE_ID,
    ProfileContext,
    ProfileError,
    ProfileNotFoundError,
    ProfileNotSelectedError,
    ProfilePermissionError,
    ActiveSpeaker,
    UserProfile,
)
from core.adaptive_greeting import AdaptiveGreetingEngine
from core.identity import (
    ActiveIdentity,
    enforce_active_addressee,
    find_asked_about_person,
)
from rag.query_sanitizer import QuerySanitizer

REPO = Path(__file__).resolve().parent.parent
V7_SCHEMA = REPO / "tests" / "fixtures" / "schema_v7.sql"


class Household:
    """Owner Aris and Cici, who agreed to be remembered, sharing one database."""

    def __init__(self, db_path: Path) -> None:
        self.context = ProfileContext()
        self.manager = MemoryManager(db_path, profile_context=self.context)
        self.feedback = ExperienceStore(db_path, profile_context=self.context)
        self.profiles = self.manager.profiles
        owner = self.profiles.get_owner()
        self.manager.rename_profile(owner.profile_id, "Aris", actor=owner)
        self.aris = self.profiles.get_owner()
        self.cici = self.profiles.register_person("Cici")
        self.guest = self.profiles.get_guest()
        self.be(self.aris)

    def be(self, profile: UserProfile) -> None:
        self.context.activate(profile.profile_id)

    def fill(self, tag: str) -> dict[str, str]:
        """Store one record of every kind for the active profile. Returns their ids."""
        mgr, store = self.manager, self.manager.longitudinal
        item = mgr.save_candidate(
            MemoryCandidate("project", "project.main", f"Proyek {tag}", 0.95, 0.8)
        ).memory
        assert item is not None
        person, _ = store.upsert_person(canonical_name=f"Teman{tag}", relationship_to_user="friend")
        thread, _ = store.upsert_thread(
            topic=f"rencana{tag}", title=f"Rencana {tag}", last_known_context=f"Konteks {tag}"
        )
        episode, _ = store.record_episode(
            topic=f"cerita{tag}",
            summary=f"Cerita {tag} tentang liburan ke pantai",
            people_ids=[person.person_id],
            linked_thread_id=thread.thread_id,
        )
        rule = mgr.interaction_rules.save_rule(
            trigger_text="selamat pagi", response_text=f"Pagi dari {tag}"
        )
        sensitive = store.save_sensitive_record(
            record_type="home_address",
            label=f"Alamat {tag}",
            plaintext_value=f"Jalan {tag} nomor 7",
            explicit_user_request=True,
        )
        mgr.save_conversation_summary(session_id=f"s-{tag}", summary_text=f"Ringkasan {tag}")
        mgr.set_setting("custom", tag)
        feedback = self.feedback.insert_feedback(
            session_id=f"s-{tag}",
            user_message=f"pesan {tag}",
            assistant_response="balasan",
            feedback_type="helpful",
        )
        self.feedback.upsert_preference("tone", f"nada {tag}")
        return {
            "item": item.memory_id,
            "person": person.person_id,
            "thread": thread.thread_id,
            "episode": episode.episode_id,
            "rule": rule.rule_id,
            "sensitive": sensitive.record_id,
            "feedback": feedback.feedback_id,
        }

    def visible_text(self) -> str:
        """Everything the active profile can list, search, or inject into a prompt."""
        mgr, store = self.manager, self.manager.longitudinal
        retriever = MemoryRetriever(mgr, top_k=8, max_context_tokens=900)
        return repr(
            [
                mgr.list_memories(status="all"),
                mgr.list_memories(status="all", search_query="Proyek"),
                mgr.list_conversation_summaries(),
                mgr.list_write_events(limit=100),
                mgr.list_extraction_events(limit=100),
                mgr.get_setting("custom"),
                store.list_people(status="all"),
                store.list_episodes(status="all"),
                store.list_episodes(status="all", search_query="cerita liburan pantai"),
                store.list_threads(status="all"),
                store.list_greeting_safe_threads(),
                [store.reveal_sensitive_record(r.record_id) for r in store.list_sensitive_records()],
                mgr.interaction_rules.list_rules(),
                mgr.interaction_rule_engine.evaluate("selamat pagi"),
                retriever.retrieve("cerita liburan ke pantai dan proyek").context_block,
                self.feedback.list_feedback(),
                self.feedback.list_preferences(),
            ]
        )


@pytest.fixture()
def home(tmp_path: Path) -> Household:
    return Household(tmp_path / "home.db")


# ----------------------------------------------------------------------
# Registration
# ----------------------------------------------------------------------


def test_fresh_database_has_one_unnamed_owner_and_one_guest(tmp_path: Path) -> None:
    manager = MemoryManager(tmp_path / "fresh.db")
    owner = manager.profiles.get_owner()
    assert owner.known_names == ()
    assert manager.profiles.list_profiles() == [owner]
    assert manager.profiles.get_guest().profile_id == GUEST_PROFILE_ID
    MemoryManager(tmp_path / "fresh.db")
    assert [p.profile_id for p in manager.profiles.list_profiles()] == [owner.profile_id]


def test_only_the_owner_may_administer_profiles(home: Household) -> None:
    store = home.profiles
    for actor in (home.cici, home.guest):
        for forbidden in (
            lambda: store.rename(home.aris.profile_id, "Budi", actor=actor),
            lambda: store.set_permissions(home.cici.profile_id, actor=actor, memory_enabled=True),
            lambda: store.delete_profile_data(home.aris.profile_id, actor=actor),
            lambda: store.delete_secondary(home.cici.profile_id, actor=actor),
            lambda: store.list_ownership_reviews(actor=actor),
        ):
            with pytest.raises(ProfilePermissionError):
                forbidden()


@pytest.mark.parametrize(
    "name", ["", "x", "cici", "ARIS", "Cassandra", "Tamu", "Pemilik", "1234", "a" * 50]
)
def test_unusable_or_duplicate_names_are_rejected(home: Household, name: str) -> None:
    with pytest.raises(ProfileError):
        home.profiles.register_person(name)


def test_mentioning_someone_never_creates_a_profile(home: Household) -> None:
    extractor = MemoryExtractor(home.manager)
    for text in (
        "Tadi aku makan sama Dina temanku",
        "Pacarku namanya Rara",
        "Cici titip salam buat kamu",
    ):
        extractor.process_turn(user_message=text, assistant_response="Oke.")
    assert {p.display_name for p in home.profiles.list_profiles()} == {"Aris", "Cici"}
    assert home.context.active_profile_id == home.aris.profile_id


# ----------------------------------------------------------------------
# Isolation
# ----------------------------------------------------------------------


def test_each_profile_sees_only_its_own_records(home: Household) -> None:
    home.fill("ArisRahasia")
    assert "ArisRahasia" in home.visible_text()

    home.be(home.cici)
    assert "ArisRahasia" not in home.visible_text()
    home.fill("CiciRahasia")
    assert "ArisRahasia" not in home.visible_text()
    assert "CiciRahasia" in home.visible_text()

    home.be(home.aris)
    assert "CiciRahasia" not in home.visible_text()
    home.be(home.guest)
    guest_view = home.visible_text()
    assert "ArisRahasia" not in guest_view and "CiciRahasia" not in guest_view


def test_known_ids_do_not_open_another_profiles_records(home: Household) -> None:
    ids = home.fill("Aris")
    home.be(home.cici)
    mgr, store = home.manager, home.manager.longitudinal
    assert mgr.get_memory(ids["item"]) is None
    assert store.get_person(ids["person"]) is None
    assert store.reveal_sensitive_record(ids["sensitive"]) is None
    assert home.feedback.get_feedback(ids["feedback"]) is None
    assert mgr.get_memory_history(ids["item"]) == []
    for delete in (
        lambda: mgr.delete_memory(ids["item"]),
        lambda: mgr.archive_memory(ids["item"]),
        lambda: store.delete_person(ids["person"]),
        lambda: store.delete_episode(ids["episode"]),
        lambda: store.delete_thread(ids["thread"]),
        lambda: store.delete_sensitive_record(ids["sensitive"]),
        lambda: mgr.interaction_rules.delete_rule(ids["rule"]),
        lambda: home.feedback.delete_feedback(ids["feedback"]),
    ):
        assert not delete()
    home.be(home.aris)
    assert "Proyek Aris" in home.visible_text() and "Cerita Aris" in home.visible_text()
    assert mgr.interaction_rules.list_rules()[0].rule_id == ids["rule"]


def test_bulk_deletion_is_limited_to_the_active_profile(home: Household) -> None:
    home.fill("Aris")
    before = home.profiles.memory_stats(home.aris.profile_id)
    home.be(home.cici)
    home.fill("Cici")
    home.manager.clear_all_memories()
    home.feedback.delete_all_personal_data()
    assert "Cerita Cici" not in home.visible_text()
    home.be(home.aris)
    assert home.profiles.memory_stats(home.aris.profile_id) == before
    assert "Cerita Aris" in home.visible_text()


def test_same_person_name_stays_separate_per_profile(home: Household) -> None:
    store = home.manager.longitudinal
    aris_dina, _ = store.upsert_person(
        canonical_name="Dina", relationship_to_user="friend", aliases=["Din"]
    )
    home.be(home.cici)
    assert store.list_people(status="all") == []
    cici_dina, action = store.upsert_person(canonical_name="Dina", relationship_to_user="sibling")
    assert action == "saved"
    assert cici_dina.person_id != aris_dina.person_id and "Din" not in cici_dina.aliases


def test_interaction_rules_follow_the_active_profile(home: Household) -> None:
    engine = home.manager.interaction_rule_engine
    home.manager.interaction_rules.save_rule(trigger_text="hai kamu", response_text="Hai Aris!")
    assert engine.evaluate("hai kamu").response_text == "Hai Aris!"
    home.be(home.cici)
    assert not engine.evaluate("hai kamu").matched
    home.be(home.aris)
    assert engine.evaluate("hai kamu").response_text == "Hai Aris!"


def test_settings_and_pause_are_per_profile(home: Household) -> None:
    home.manager.pause_auto_memory()
    home.be(home.cici)
    assert home.manager.is_auto_memory_enabled()
    home.be(home.aris)
    assert not home.manager.is_auto_memory_enabled()


def test_no_selected_profile_means_no_personal_data(home: Household) -> None:
    home.fill("Aris")
    home.context.clear()
    mgr = home.manager
    for access in (
        mgr.list_memories,
        mgr.longitudinal.list_episodes,
        mgr.interaction_rules.list_rules,
        mgr.clear_all_memories,
        home.feedback.list_feedback,
        lambda: ActiveIdentity.load(mgr),
        lambda: QuerySanitizer.collect_private_memory_values(mgr),
    ):
        with pytest.raises(ProfileNotSelectedError):
            access()


def test_background_work_stays_with_the_profile_that_sent_the_message(home: Household) -> None:
    home.be(home.cici)
    with home.context.bound(home.aris.profile_id):
        home.fill("Aris")
    assert "Cerita Aris" not in home.visible_text()
    assert home.context.active_profile_id == home.cici.profile_id


# ----------------------------------------------------------------------
# Guests and permissions
# ----------------------------------------------------------------------


def _owned_rows(db_path: Path, profile_id: str) -> int:
    conn = sqlite3.connect(db_path)
    try:
        return sum(
            conn.execute(f"SELECT COUNT(*) FROM {t} WHERE profile_id = ?", (profile_id,)).fetchone()[0]
            for t in (*ALL_OWNED_TABLE_NAMES, "conversation_sessions")
        )
    finally:
        conn.close()


def test_guest_sessions_leave_nothing_behind(home: Household) -> None:
    home.be(home.guest)
    session = home.profiles.start_session(GUEST_PROFILE_ID)
    extractor = MemoryExtractor(home.manager)
    for text in (
        "Namaku Rani dan aku kerja di bank",
        "Simpan cerita ini: tadi aku ketemu Dina di kampus dan kami ngobrol lama",
        "Ingat ya alamat rumahku Jalan Mawar nomor 3",
    ):
        batch = extractor.process_turn(user_message=text, assistant_response="Oke.")
        assert batch.total_persisted == 0
    AdaptiveGreetingEngine(home.manager).generate_greeting(session_id=session.session_id)
    with pytest.raises(MemoryPolicyRejectedError):
        home.manager.interaction_rules.save_rule(trigger_text="hai", response_text="halo")
    with pytest.raises(ValidationError):
        home.feedback.insert_feedback(
            session_id="g", user_message="a", assistant_response="b", feedback_type="helpful"
        )
    home.profiles.record_turn(session)
    home.profiles.end_session(session, "switched")
    assert _owned_rows(home.manager.db_path, GUEST_PROFILE_ID) == 1
    (visit,) = home.profiles.list_visits(actor=home.aris)
    assert (visit.name, visit.turn_count, visit.topics, visit.highlights) == (None, 1, (), ())


def test_memory_permission_stops_storage_but_keeps_existing_memories(home: Household) -> None:
    home.be(home.cici)
    home.fill("Cici")
    home.profiles.set_permissions(home.cici.profile_id, actor=home.aris, memory_enabled=False)
    batch = MemoryExtractor(home.manager).process_turn(
        user_message="Aku lagi ngerjain proyek tanaman hias", assistant_response="Oke."
    )
    assert batch.status == "skipped_profile_memory_disabled" and batch.total_persisted == 0
    assert not home.manager.is_auto_memory_enabled()
    assert "Cerita Cici" in home.visible_text()


def test_self_deletion_follows_the_owners_permission(home: Household) -> None:
    home.fill("Aris")
    home.be(home.cici)
    home.fill("Cici")
    cici_id = home.cici.profile_id
    denied = home.profiles.set_permissions(cici_id, actor=home.aris, allow_self_delete=False)
    with pytest.raises(ProfilePermissionError):
        home.profiles.delete_profile_data(cici_id, actor=denied)
    allowed = home.profiles.set_permissions(cici_id, actor=home.aris, allow_self_delete=True)
    home.profiles.delete_profile_data(cici_id, actor=allowed)
    assert _owned_rows(home.manager.db_path, cici_id) == 0
    home.be(home.aris)
    assert "Cerita Aris" in home.visible_text()


def test_owner_can_remove_a_secondary_profile_without_losing_anything(home: Household) -> None:
    home.fill("Aris")
    before = _owned_rows(home.manager.db_path, home.aris.profile_id)
    home.be(home.cici)
    home.fill("Cici")
    home.be(home.aris)
    home.profiles.delete_secondary(home.cici.profile_id, actor=home.aris)
    with pytest.raises(ProfileNotFoundError):
        home.profiles.get(home.cici.profile_id)
    assert _owned_rows(home.manager.db_path, home.aris.profile_id) == before


# ----------------------------------------------------------------------
# Database guards
# ----------------------------------------------------------------------


def test_triggers_reject_ownership_mistakes(home: Household) -> None:
    aris_ids = home.fill("Aris")
    session = home.profiles.start_session(home.aris.profile_id)
    home.be(home.cici)
    cici_ids = home.fill("Cici")
    aris, cici = home.aris.profile_id, home.cici.profile_id
    conn = sqlite3.connect(home.manager.db_path)
    try:
        for statement, reason in (
            (f"UPDATE memory_episodes SET profile_id = '{cici}' WHERE profile_id = '{aris}'",
             "immutable"),
            (f"UPDATE conversation_sessions SET profile_id = '{cici}' "
             f"WHERE session_id = '{session.session_id}'", "locked"),
            ("INSERT INTO memory_items DEFAULT VALUES", "required"),
            (f"INSERT INTO memory_episode_people (episode_id, person_id, profile_id) "
             f"VALUES ('{cici_ids['episode']}', '{aris_ids['person']}', '{cici}')", "cross-profile"),
            (f"UPDATE memory_episodes SET linked_thread_id = '{aris_ids['thread']}' "
             f"WHERE episode_id = '{cici_ids['episode']}'", "cross-profile"),
            (f"INSERT INTO feedback_records (feedback_id, profile_id) "
             f"VALUES ('g', '{GUEST_PROFILE_ID}')", "guest"),
        ):
            with pytest.raises(sqlite3.IntegrityError, match=reason):
                conn.execute(statement)
    finally:
        conn.close()


def _sql_literals(path: Path) -> Iterator[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    parts_of_fstrings = {
        id(v) for n in ast.walk(tree) if isinstance(n, ast.JoinedStr) for v in n.values
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            yield node.lineno, ast.unparse(node)
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in parts_of_fstrings
        ):
            yield node.lineno, node.value


def _lines_with_a_scoped_clause_list(path: Path) -> set[int]:
    """Lines of functions that build their WHERE from a list starting with the owner."""
    lines: set[int] = set()
    for function in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(function, ast.FunctionDef):
            continue
        for node in ast.walk(function):
            if (
                isinstance(node, (ast.Assign, ast.AnnAssign))
                and isinstance(node.value, ast.List)
                and node.value.elts
                and isinstance(node.value.elts[0], ast.Constant)
                and re.fullmatch(
                    r"(\w+\.)?profile_id = active_profile\(\)", str(node.value.elts[0].value)
                )
            ):
                lines.update(range(function.lineno, (function.end_lineno or 0) + 1))
    return lines


def test_every_statement_on_a_personal_table_is_scoped() -> None:
    """A query that forgets the owner must not reach the repository."""
    tables = "|".join(ALL_OWNED_TABLE_NAMES)
    statement = re.compile(
        rf"\b(?:FROM|UPDATE|JOIN|INTO)\s+(?:{tables})\b(?!\s*\.)"
    )
    unscoped = []
    for folder in ("continual_learning", "core", "desktop", "rag"):
        for path in (REPO / folder).rglob("*.py"):
            if path.name in ("user_profiles.py", "model_monitor.py"):
                continue  # ownership itself, and per-model totals without any content
            scoped_lines = _lines_with_a_scoped_clause_list(path)
            for line, literal in _sql_literals(path):
                if "interaction_rules_v6" in literal:
                    continue  # schema v6 rebuild, which runs before ownership exists
                if (
                    statement.search(literal)
                    and "active_profile()" not in literal
                    and line not in scoped_lines
                ):
                    unscoped.append(f"{path.name}:{line}: {' '.join(literal.split())[:80]}")
    assert unscoped == []


# ----------------------------------------------------------------------
# Migration of an existing single-user database
# ----------------------------------------------------------------------


def _legacy_database(path: Path) -> None:
    """A v7 database as a single-user CASSANDRA left it, with synthetic content."""
    conn = sqlite3.connect(path)
    conn.executescript(V7_SCHEMA.read_text(encoding="utf-8"))
    now = "2026-12-10T08:00:00+00:00"

    def insert(table: str, **values: Any) -> None:
        for _, name, kind, notnull, default, pk in conn.execute(f"PRAGMA table_info({table})"):
            if name not in values and (notnull or pk) and default is None:
                if name.endswith("_at") or name == "timestamp":
                    values[name] = now
                else:
                    values[name] = 1 if kind.upper() in ("INTEGER", "REAL") else name
        marks = ", ".join("?" for _ in values)
        conn.execute(
            f"INSERT INTO {table} ({', '.join(values)}) VALUES ({marks})", tuple(values.values())
        )

    for version in range(1, 8):
        insert("memory_schema_migrations", version=version)
    insert("schema_migrations", version=1)
    for version in (1, 2):
        insert("monitoring_schema_migrations", version=version)
    insert("memory_items", memory_id="m1", category="profile", memory_key="profile.preferred_name",
           memory_value="Aris", status="active")
    insert("memory_items", memory_id="m2", category="project", memory_key="project.main",
           memory_value="aplikasi pencatat", status="active")
    insert("memory_history", history_id="h1", memory_id="m1", action="created")
    insert("memory_people", person_id="p1", canonical_name="Cici", status="active")
    insert("memory_threads", thread_id="t1", topic="liburan", title="Liburan", status="ongoing",
           last_known_context="Aris dan Cici mau ke pantai")
    insert("memory_episodes", episode_id="e1", topic="pantai", status="active",
           summary="Aris pergi ke pantai bersama Cici", linked_thread_id="t1")
    insert("memory_episodes", episode_id="e2", topic="berbagi", status="active",
           summary="Yang tadi ngobrol sama kamu itu Cici, bukan aku")
    insert("memory_episodes", episode_id="e3", topic="kenalan", status="active",
           summary="Hai aku Cici, aku lagi sedih soal kerjaan")
    insert("memory_episode_people", episode_id="e1", person_id="p1")
    insert("memory_settings", setting_key="auto_memory_enabled", setting_value="true")
    insert("interaction_rules", rule_id="r1", trigger_text="pagi", normalized_trigger="pagi",
           response_text="Pagi Aris", enabled=1)
    conn.commit()
    conn.close()


def _dump(path: Path) -> dict[str, list[tuple[Any, ...]]]:
    """Every row of every ordinary table, ignoring columns that migrations added."""
    conn = sqlite3.connect(path)
    try:
        names = [
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
            if "_fts" not in r[0] and not r[0].startswith("sqlite_")
        ]
        result = {}
        for table in names:
            cols = sorted(
                r[1]
                for r in conn.execute(f"PRAGMA table_info({table})")
                if r[1] not in ("profile_id", "attribution_json", "detail")
            )
            rows = conn.execute(f"SELECT {', '.join(cols)} FROM {table}").fetchall()
            result[table] = sorted(rows, key=repr)
        return result
    finally:
        conn.close()


def test_migration_preserves_every_row_and_assigns_the_owner(tmp_path: Path) -> None:
    db = tmp_path / "legacy.db"
    _legacy_database(db)
    before = _dump(db)
    manager = MemoryManager(db)
    after = _dump(db)
    for table, rows in before.items():
        if table != "memory_schema_migrations":
            assert after[table] == rows, table

    backup = manager.last_migration_backup_path
    assert backup is not None and verify_database_integrity(backup)[0]
    assert _dump(backup) == before

    owner = manager.profiles.get_owner()
    assert (owner.profile_id, owner.display_name) == ("user_aris", "Aris")
    assert [p.display_name for p in manager.profiles.list_profiles()] == ["Aris"]
    assert {p.canonical_name for p in manager.longitudinal.list_people()} == {"Cici"}
    episode = next(
        e for e in manager.longitudinal.list_episodes(status="all") if e.episode_id == "e1"
    )
    assert episode.linked_thread_id == "t1" and tuple(episode.people_names) == ("Cici",)

    conn = sqlite3.connect(db)
    try:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        indexes = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index'")}
        assert {"idx_memory_items_profile", "idx_memory_episodes_profile"} <= indexes
    finally:
        conn.close()


def test_uncertain_records_are_flagged_instead_of_assigned(tmp_path: Path) -> None:
    db = tmp_path / "legacy.db"
    _legacy_database(db)
    manager = MemoryManager(db)
    owner = manager.profiles.get_owner()
    reviews = {r.record_id: r for r in manager.profiles.list_ownership_reviews(actor=owner)}
    assert set(reviews) == {"e2", "e3"}
    assert reviews["e2"].provisional_profile_id == owner.profile_id
    assert reviews["e3"].is_quarantined
    visible = {e.episode_id for e in manager.longitudinal.list_episodes(status="all")}
    assert visible == {"e1", "e2"}

    cici = manager.profiles.register_person("Cici")
    with pytest.raises(ProfilePermissionError):
        manager.profiles.resolve_ownership_review(
            reviews["e2"], actor=owner, assign_to=cici.profile_id
        )
    manager.profiles.resolve_ownership_review(reviews["e3"], actor=owner, assign_to=cici.profile_id)
    with manager.profile_context.bound(cici.profile_id):
        assert [e.episode_id for e in manager.longitudinal.list_episodes(status="all")] == ["e3"]
    manager.profiles.resolve_ownership_review(
        reviews["e2"], actor=owner, assign_to=owner.profile_id
    )
    assert manager.profiles.list_ownership_reviews(actor=owner) == []


@pytest.mark.parametrize("stores", [(MemoryManager, ExperienceStore), (ExperienceStore, MemoryManager)])
def test_migration_runs_once_whichever_store_opens_first(tmp_path: Path, stores: Any) -> None:
    db = tmp_path / "legacy.db"
    _legacy_database(db)
    for store in (*stores, *stores):
        store(db)
    assert len(list((tmp_path / "backups").glob("*.db"))) == 1
    manager = MemoryManager(db)
    assert len(manager.profiles.list_profiles()) == 1
    assert manager.get_memory_schema_version() == CURRENT_MEMORY_SCHEMA_VERSION


@pytest.mark.parametrize("version", [8, 9])
def test_a_database_from_an_earlier_version_only_gains_columns(tmp_path: Path, version: int) -> None:
    added_since = [_SOCIAL_COLUMNS] + ([_PERSON_COLUMNS] if version == 8 else [])
    db = tmp_path / "old.db"
    manager = MemoryManager(db)
    owner = manager.profiles.get_owner()
    manager.rename_profile(owner.profile_id, "Aris", actor=owner)
    cici = manager.profiles.register_person("Cici")
    with manager.profile_context.bound(cici.profile_id):
        MemoryExtractor(manager).process_turn(
            user_message="Simpan cerita ini: kemarin aku mulai kelas melukis", source_request_id="r1"
        )
    conn = sqlite3.connect(db)
    for (trigger,) in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'trigger' AND name LIKE '%needs_consent'"
    ).fetchall():
        conn.execute(f"DROP TRIGGER {trigger}")
    conn.execute("DROP TABLE relationship_records")
    for by_table in added_since:  # back to how the earlier version left it
        for table, columns in by_table.items():
            for name, _ in columns:
                conn.execute(f"ALTER TABLE {table} DROP COLUMN {name}")
    conn.execute("DELETE FROM memory_schema_migrations WHERE version > ?", (version,))
    conn.commit()
    conn.close()
    before = _dump(db)

    upgraded = MemoryManager(db)
    backup = upgraded.last_migration_backup_path
    assert (
        backup is not None
        and f"pre_v{CURRENT_MEMORY_SCHEMA_VERSION}" in backup.name
        and _dump(backup) == before
    )
    added = {name for by_table in added_since for cols in by_table.values() for name, _ in cols}
    conn = sqlite3.connect(db)
    try:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        for table, rows in before.items():
            if table == "memory_schema_migrations":
                continue
            columns = [r[1] for r in conn.execute(f"PRAGMA table_info({table})")]
            kept = ", ".join(
                sorted(c for c in columns if c not in added | {"profile_id", "attribution_json", "detail"})
            )
            assert sorted(conn.execute(f"SELECT {kept} FROM {table}").fetchall(), key=repr) == rows
    finally:
        conn.close()
    with upgraded.profile_context.bound(cici.profile_id):
        (episode,) = upgraded.longitudinal.list_episodes()
    assert "melukis" in episode.summary
    assert (episode.attribution is None) is (version == 8), "unknown stays unknown"
    assert upgraded.profiles.get(cici.profile_id).has_memory_space, "she agreed before this version"


def test_failed_migration_leaves_the_database_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "legacy.db"
    _legacy_database(db)
    before = _dump(db)

    def _fail(_conn: sqlite3.Connection) -> None:
        raise RuntimeError("disk full")

    monkeypatch.setattr("continual_learning.user_profiles._create_ownership_guards", _fail)
    with pytest.raises(Exception, match="disk full"):
        MemoryManager(db)
    assert _dump(db) == before
    monkeypatch.undo()
    assert MemoryManager(db).profiles.get_owner().display_name == "Aris"


def test_a_backup_restores_the_previous_state(tmp_path: Path) -> None:
    db = tmp_path / "legacy.db"
    _legacy_database(db)
    manager = MemoryManager(db)
    backup = manager.last_migration_backup_path
    assert backup is not None
    manager.clear_all_memories()
    for leftover in (db, Path(f"{db}-wal"), Path(f"{db}-shm")):
        leftover.unlink(missing_ok=True)
    shutil.copy2(backup, db)
    restored = MemoryManager(db)
    assert {e.episode_id for e in restored.longitudinal.list_episodes(status="all")} == {"e1", "e2"}
    assert restored.profiles.get_owner().profile_id == "user_aris"


# ----------------------------------------------------------------------
# Identity grounding
# ----------------------------------------------------------------------


def test_identity_block_comes_from_the_profile_database(home: Household) -> None:
    home.be(home.aris)
    block = ActiveIdentity.load(home.manager).prompt_block
    assert "- Name: Aris" in block and "- Role: pemilik perangkat" in block
    home.be(home.cici)
    block = ActiveIdentity.load(home.manager).prompt_block
    assert "- Name: Cici" in block and "BUKAN pemilik perangkat" in block
    assert "Jangan memanggilnya Aris" in block and "tidak disimpan" not in block
    home.be(home.guest)
    block = ActiveIdentity.load(home.manager).prompt_block
    assert "(belum diketahui)" in block and "tidak disimpan" in block


def test_introducing_another_name_does_not_rename_the_owner(home: Household) -> None:
    batch = MemoryExtractor(home.manager).process_turn(
        user_message="Namaku Budi, aku kerja di bank", assistant_response="Halo."
    )
    assert batch.total_persisted == 0
    assert home.profiles.get_owner().display_name == "Aris"


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("Hai Aris! Apa kabar?", "Hai Cici! Apa kabar?"),
        ("Terima kasih, Aris.", "Terima kasih, Cici."),
        (
            "Aku dengar kamu pergi bareng Aris kemarin.",
            "Aku dengar kamu pergi bareng Aris kemarin.",
        ),
    ],
)
def test_replies_never_greet_a_secondary_user_as_the_owner(
    home: Household, reply: str, expected: str
) -> None:
    cici, aris = ActiveSpeaker.of(home.cici), ActiveSpeaker.of(home.aris)
    assert enforce_active_addressee(reply, cici, "Aris") == expected
    assert enforce_active_addressee(reply, aris, "Aris") == reply


@pytest.mark.parametrize(
    ("message", "asked"),
    [
        ("Cici habis cerita apa ke kamu?", True),
        ("Si cici bilang apa aja sama kamu", True),
        ("Cici lagi kenapa? Dia curhat apa ke kamu?", True),
        ("Cici pernah ngobrol sama kamu?", True),
        ("Aku udah cerita apa aja ke kamu soal Cici?", False),
        ("Cici cerita ke aku kalau dia capek", False),
        ("Kata Cici kamu lucu, dia bilang gitu ke aku", False),
        ("Menurutmu aku harus bilang apa ke Cici?", False),
        ("Dina cerita apa ke kamu?", False),
        ("Aris cerita apa ke kamu?", False),
    ],
)
def test_questions_about_another_users_chats_are_recognized(
    home: Household, message: str, asked: bool
) -> None:
    found = find_asked_about_person(message, home.manager)
    assert (found.name if found else None) == ("Cici" if asked else None)


def test_greeting_and_name_lookup_use_the_active_profile(home: Household) -> None:
    greeter = AdaptiveGreetingEngine(home.manager)
    home.fill("Aris")
    home.be(home.cici)
    greeting = greeter.generate_greeting(session_id="c1").message
    assert "Cici" in greeting and "Aris" not in greeting
    answer = PersonalFactResolver(home.manager).resolve("siapa namaku?")
    assert answer is not None and "Cici" in answer.response_text
    home.be(home.guest)
    greeting = greeter.generate_greeting(session_id="g1").message
    assert "Aris" not in greeting and "Cici" not in greeting


def test_retrieved_context_names_the_person_it_belongs_to(home: Household) -> None:
    home.be(home.cici)
    MemoryExtractor(home.manager).process_turn(
        user_message="Aku sedang mengerjakan proyek kebun hidroponik", assistant_response="Seru."
    )
    block = MemoryRetriever(home.manager).retrieve("proyek kebun hidroponik").context_block
    assert "Cici" in block and "Aris" not in block


def test_outgoing_searches_filter_every_registered_name(home: Household) -> None:
    for profile in (home.aris, home.cici, home.guest):
        home.be(profile)
        values = {v.lower() for v in QuerySanitizer.collect_private_memory_values(home.manager)}
        assert {"aris", "cici"} <= values
