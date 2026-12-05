"""Runs sql/001_live_transcription.sql against a real Postgres.

Needs the optional packages `pgserver` and `psycopg2-binary`; skipped when they are absent.
A minimal Supabase stand-in (roles, auth.uid(), storage.objects) is created first.
"""

import json
import uuid
from pathlib import Path

import pytest

pgserver = pytest.importorskip("pgserver")
psycopg2 = pytest.importorskip("psycopg2")

SQL = (Path(__file__).resolve().parents[1] / "sql" / "001_live_transcription.sql").read_text(encoding="utf-8")

SUPABASE_STANDIN = """
do $$ begin
  if not exists (select from pg_roles where rolname = 'anon') then create role anon nologin; end if;
  if not exists (select from pg_roles where rolname = 'authenticated') then create role authenticated nologin; end if;
  if not exists (select from pg_roles where rolname = 'service_role') then
    create role service_role nologin bypassrls;
  end if;
end $$;
create schema auth;
create table auth.users (id uuid primary key);
create function auth.uid() returns uuid language sql stable as
  $$ select nullif(current_setting('request.jwt.claim.sub', true), '')::uuid $$;
create schema storage;
create table storage.objects (id uuid default gen_random_uuid(), bucket_id text, name text);
alter table storage.objects enable row level security;
create function storage.foldername(name text) returns text[] language sql as
  $$ select string_to_array(regexp_replace(name, '/[^/]*$', ''), '/') $$;
create publication supabase_realtime;
grant usage on schema auth, storage, public to anon, authenticated, service_role;
grant insert on storage.objects to authenticated;
grant all on storage.objects to service_role;
grant select on auth.users to authenticated, service_role;
"""


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    return pgserver.get_server(tmp_path_factory.mktemp("pg"))


class Db:
    def __init__(self, uri):
        self.uri = uri

    def connect(self, role="service_role", user=None):
        conn = psycopg2.connect(self.uri)
        conn.autocommit = True
        cur = conn.cursor()
        if role:  # None = stay the superuser
            cur.execute(f"set role {role}")
        if user:
            cur.execute("select set_config('request.jwt.claim.sub', %s, false)", (user,))
        return conn

    def run(self, sql, params=None, role="service_role", user=None):
        conn = self.connect(role, user)
        try:
            cur = conn.cursor()
            cur.execute(sql, params)
            return cur.fetchall() if cur.description else None
        finally:
            conn.close()


@pytest.fixture
def db(server):
    name = "t" + uuid.uuid4().hex[:10]
    admin = psycopg2.connect(server.get_uri())
    admin.autocommit = True
    admin.cursor().execute(f"create database {name}")
    admin.close()
    uri = server.get_uri(database=name)
    conn = psycopg2.connect(uri)
    conn.autocommit = True
    conn.cursor().execute(SUPABASE_STANDIN)
    conn.cursor().execute(SQL)
    conn.close()
    return Db(uri)


def _user(db):
    uid = str(uuid.uuid4())
    db.run("insert into auth.users (id) values (%s)", (uid,), role=None)
    return uid


def _session(db, uid, **extra):
    row = db.run(
        "insert into live_sessions (language) values (%s) returning id",
        (extra.get("language"),), role="authenticated", user=uid,
    )
    return str(row[0][0])


def _chunk(db, uid, session, index, start=None, duration=30):
    path = f"live/{uid}/{session}/{index}.aac"
    db.run(
        "insert into live_chunks (session_id, chunk_index, audio_object_path, start_seconds, duration_seconds)"
        " values (%s, %s, %s, %s, %s)",
        (session, index, path, start if start is not None else index * 30, duration),
        role="authenticated", user=uid,
    )


def _claim(db, worker="w1", lease=300):
    return db.run("select * from claim_live_chunk(%s, %s)", (worker, lease))


def test_migration_is_idempotent(db):
    db.run("select 1")
    conn = db.connect("service_role")
    conn.close()
    admin = psycopg2.connect(db.uri)
    admin.autocommit = True
    admin.cursor().execute(SQL)  # second run must not fail
    admin.close()


def test_chunks_are_claimed_in_order_with_previous_text(db):
    uid = _user(db)
    s = _session(db, uid)
    for i in range(3):
        _chunk(db, uid, s, i)

    first = _claim(db)
    assert len(first) == 1 and first[0][1] == 0 and first[0][10] is None  # chunk 0, no context
    # chunk 1 must wait for chunk 0, even though a worker is free
    assert _claim(db, "w2") == []

    done = db.run("select * from complete_live_chunk(%s, 0, 'w1', 'hello there', %s::jsonb, 'en', 0.95)",
                  (s, json.dumps([{"start": 0, "end": 2, "text": "hello there"}])))
    assert len(done) == 1
    second = _claim(db, "w2")
    assert second[0][1] == 1 and second[0][10] == "hello there"  # previous_text carried over
    assert second[0][8] == "en"  # language now locked for the session


def test_oldest_session_is_served_first(db):
    a, b = _user(db), _user(db)
    sa, sb = _session(db, a), _session(db, b)
    _chunk(db, a, sa, 0)
    _chunk(db, b, sb, 0)
    assert str(_claim(db)[0][0]) == sa


def test_only_the_lease_holder_can_finish_a_chunk(db):
    uid = _user(db)
    s = _session(db, uid)
    _chunk(db, uid, s, 0)
    _claim(db, "w1")
    assert db.run("select * from complete_live_chunk(%s, 0, 'intruder', 'x', '[]'::jsonb, 'en', 1)", (s,)) == []
    assert db.run("select * from renew_live_chunk_lease(%s, 0, 'intruder', 60)", (s,)) == []
    assert len(db.run("select * from renew_live_chunk_lease(%s, 0, 'w1', 60)", (s,))) == 1


def test_expired_lease_returns_the_chunk_to_the_queue(db):
    uid = _user(db)
    s = _session(db, uid)
    _chunk(db, uid, s, 0)
    _claim(db, "w1", lease=300)
    db.run("update live_chunks set locked_until = now() - interval '1 second'")
    again = _claim(db, "w2")
    assert len(again) == 1 and again[0][6] == 2  # second attempt
    # the dead worker can no longer complete it
    assert db.run("select * from complete_live_chunk(%s, 0, 'w1', 'late', '[]'::jsonb, 'en', 1)", (s,)) == []


def test_retry_then_permanent_failure_unblocks_the_next_chunk(db):
    uid = _user(db)
    s = _session(db, uid)
    _chunk(db, uid, s, 0)
    _chunk(db, uid, s, 1)
    for attempt in range(1, 4):
        got = _claim(db, "w1")
        assert got[0][1] == 0 and got[0][6] == attempt
        assert len(db.run("select * from fail_live_chunk(%s, 0, 'w1', 'BOOM', true, 0)", (s,))) == 1
    status = db.run("select status, error_code from live_chunks where chunk_index = 0")
    assert status == [("failed", "BOOM")]
    nxt = _claim(db, "w1")
    assert nxt[0][1] == 1 and nxt[0][10] is None  # failed chunk contributes no context


def test_retry_delay_hides_the_chunk_and_blocks_the_next(db):
    uid = _user(db)
    s = _session(db, uid)
    _chunk(db, uid, s, 0)
    _chunk(db, uid, s, 1)
    _claim(db, "w1")
    db.run("select * from fail_live_chunk(%s, 0, 'w1', 'TEMP', true, 600)", (s,))
    assert _claim(db, "w1") == []  # 0 is waiting out its delay; 1 must not jump ahead


def test_non_retryable_failure_is_final(db):
    uid = _user(db)
    s = _session(db, uid)
    _chunk(db, uid, s, 0)
    _claim(db, "w1")
    db.run("select * from fail_live_chunk(%s, 0, 'w1', 'BAD_MODEL', false, 0)", (s,))
    assert db.run("select status from live_chunks") == [("failed",)]


def test_language_lock_requires_confidence_and_respects_user_choice(db):
    uid = _user(db)
    auto = _session(db, uid)
    chosen = _session(db, uid, language="hi")
    for s in (auto, chosen):
        _chunk(db, uid, s, 0)
    for _ in range(2):
        row = _claim(db)
        sess = str(row[0][0])
        db.run("select * from complete_live_chunk(%s, 0, 'w1', 't', '[]'::jsonb, 'en', 0.5)", (sess,))
    assert db.run("select detected_language from live_sessions") == [(None,), (None,)]  # not confident enough

    _chunk(db, uid, auto, 1)
    _chunk(db, uid, chosen, 1)
    for _ in range(2):
        row = _claim(db)
        db.run("select * from complete_live_chunk(%s, 1, 'w1', 't', '[]'::jsonb, 'en', 0.9)", (str(row[0][0]),))
    rows = dict(db.run("select id::text, detected_language from live_sessions"))
    assert rows[auto] == "en" and rows[chosen] is None  # an explicit user language is never overridden


# ---- security -----------------------------------------------------------------------------

def test_users_cannot_see_each_others_sessions_or_chunks(db):
    a, b = _user(db), _user(db)
    s = _session(db, a)
    _chunk(db, a, s, 0)
    assert db.run("select count(*) from live_sessions", role="authenticated", user=b) == [(0,)]
    assert db.run("select count(*) from live_chunks", role="authenticated", user=b) == [(0,)]
    assert db.run("select count(*) from live_chunks", role="authenticated", user=a) == [(1,)]


def test_chunk_insert_policy_rejects_tampering(db):
    a, b = _user(db), _user(db)
    s = _session(db, a)
    good = f"live/{a}/{s}/0.aac"

    def attempt(user, path=good, status="queued", text=None, idx=0, session=s):
        return db.run(
            "insert into live_chunks (session_id, chunk_index, audio_object_path, start_seconds,"
            " duration_seconds, status, text) values (%s, %s, %s, 0, 30, %s, %s)",
            (session, idx, path, status, text), role="authenticated", user=user,
        )

    with pytest.raises(psycopg2.Error):
        attempt(b)  # another user's session
    with pytest.raises(psycopg2.Error):
        attempt(a, status="succeeded")
    with pytest.raises(psycopg2.Error):
        attempt(a, text="forged transcript")
    with pytest.raises(psycopg2.Error):
        attempt(a, path=f"live/{b}/{s}/0.aac")  # someone else's storage folder
    with pytest.raises(psycopg2.Error):
        attempt(a, path=f"live/{a}/{s}/9.aac")  # path must match the chunk index
    attempt(a)  # the honest insert works


def test_closed_sessions_accept_no_more_chunks(db):
    a = _user(db)
    s = _session(db, a)
    db.run(
        "update live_sessions set status = 'closed', closed_at = now() where id = %s",
        (s,),
        role="authenticated",
        user=a,
    )
    with pytest.raises(psycopg2.Error):
        _chunk(db, a, s, 0)


def test_clients_cannot_modify_or_delete_chunks_or_run_worker_functions(db):
    a = _user(db)
    s = _session(db, a)
    _chunk(db, a, s, 0)
    with pytest.raises(psycopg2.Error):
        db.run("update live_chunks set text = 'forged'", role="authenticated", user=a)
    with pytest.raises(psycopg2.Error):
        db.run("delete from live_chunks", role="authenticated", user=a)
    with pytest.raises(psycopg2.Error):
        db.run("select * from claim_live_chunk('x', 60)", role="authenticated", user=a)
    with pytest.raises(psycopg2.Error):
        db.run("select * from claim_live_chunk('x', 60)", role="anon")


def test_session_owner_can_close_but_not_resurrect_or_forge(db):
    a = _user(db)
    s = _session(db, a)
    db.run(
        "update live_sessions set status = 'closed', closed_at = now() where id = %s",
        (s,),
        role="authenticated",
        user=a,
    )
    with pytest.raises(psycopg2.Error):
        db.run("update live_sessions set status = 'failed' where id = %s", (s,), role="authenticated", user=a)


def test_storage_policy_confines_uploads_to_the_users_live_folder(db):
    a, b = _user(db), _user(db)
    ins = "insert into storage.objects (bucket_id, name) values (%s, %s)"
    db.run(ins, ("meeting-audio", f"live/{a}/s/0.aac"), role="authenticated", user=a)
    for bucket, name in [("meeting-audio", f"live/{b}/s/0.aac"), ("meeting-audio", f"{a}/other.mp3"),
                         ("other-bucket", f"live/{a}/s/0.aac")]:
        with pytest.raises(psycopg2.Error):
            db.run(ins, (bucket, name), role="authenticated", user=a)
