-- SECURITY-ALIGNED REFERENCE COPY
-- Canonical migration source: meeting-intelligence-api/supabase/migrations/20261127143152_hardened_live_transcription.sql
-- This file mirrors the hardened, column-restricted live-transcription schema and policies.
-- The Whisper Supabase project already has migration 20261127143152 applied.
-- Do not manually re-run this reference file against that production project.
-- Make schema changes in the API repository's migration history, then reconcile this copy.
--
-- Reconstructed source for applied migration 20261127143152_hardened_live_transcription.
-- Rebuilt from the current Whisper test-data schema, constraints, indexes, RLS
-- policies, grants and pg_get_functiondef output on 30 November 2026.
-- This file restores source control for the already-applied migration version;
-- it is not a byte-for-byte recovery of the original SQL editor script.

create table if not exists public.live_sessions (
    id uuid primary key default gen_random_uuid(),
    owner_id uuid not null default auth.uid()
        references auth.users(id) on delete cascade,
    status text not null default 'recording'
        check (status in ('recording', 'closed', 'failed')),
    language text,
    detected_language text,
    requested_model text,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now(),
    closed_at timestamptz
);

create table if not exists public.live_chunks (
    session_id uuid not null
        references public.live_sessions(id) on delete cascade,
    chunk_index integer not null check (chunk_index >= 0),
    owner_id uuid not null default auth.uid()
        references auth.users(id) on delete cascade,
    audio_object_path text not null,
    start_seconds numeric not null check (start_seconds >= 0),
    duration_seconds numeric not null check (duration_seconds > 0),
    status text not null default 'queued'
        check (status in ('queued', 'processing', 'succeeded', 'failed')),
    attempt_count integer not null default 0,
    max_attempts integer not null default 3,
    locked_by text,
    locked_until timestamptz,
    available_at timestamptz not null default now(),
    text text,
    segments jsonb not null default '[]'::jsonb,
    language text,
    error_code text,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now(),
    completed_at timestamptz,
    primary key (session_id, chunk_index)
);

create index if not exists live_sessions_owner_idx
    on public.live_sessions (owner_id, created_at desc);
create index if not exists live_chunks_claim_idx
    on public.live_chunks (available_at, created_at)
    where status in ('queued', 'processing');

alter table public.live_sessions enable row level security;
alter table public.live_chunks enable row level security;

drop policy if exists live_sessions_select on public.live_sessions;
create policy live_sessions_select
on public.live_sessions for select
using (owner_id = (select auth.uid()));

drop policy if exists live_sessions_insert on public.live_sessions;
create policy live_sessions_insert
on public.live_sessions for insert
with check (
    owner_id = (select auth.uid())
    and status = 'recording'
    and detected_language is null
);

drop policy if exists live_sessions_update on public.live_sessions;
create policy live_sessions_update
on public.live_sessions for update
using (
    owner_id = (select auth.uid())
    and status = 'recording'
)
with check (
    owner_id = (select auth.uid())
    and status = 'closed'
    and closed_at is not null
);

drop policy if exists live_chunks_select on public.live_chunks;
create policy live_chunks_select
on public.live_chunks for select
using (owner_id = (select auth.uid()));

drop policy if exists live_chunks_insert on public.live_chunks;
create policy live_chunks_insert
on public.live_chunks for insert
with check (
    owner_id = (select auth.uid())
    and status = 'queued'
    and attempt_count = 0
    and max_attempts = 3
    and locked_by is null
    and locked_until is null
    and text is null
    and segments = '[]'::jsonb
    and language is null
    and error_code is null
    and audio_object_path = (
        'live/' || (select auth.uid())::text || '/' ||
        session_id::text || '/' || chunk_index::text || '.aac'
    )
    and exists (
        select 1
        from public.live_sessions s
        where s.id = live_chunks.session_id
          and s.owner_id = (select auth.uid())
          and s.status = 'recording'
    )
);

revoke all on table public.live_sessions, public.live_chunks from public, anon, authenticated;
grant select on table public.live_sessions, public.live_chunks to authenticated;
grant insert (language) on table public.live_sessions to authenticated;
grant update (status, closed_at) on table public.live_sessions to authenticated;
grant insert (
    session_id, chunk_index, audio_object_path, start_seconds, duration_seconds
) on table public.live_chunks to authenticated;
grant all on table public.live_sessions, public.live_chunks to service_role;

create or replace function public.claim_live_chunk(
    p_worker_id text,
    p_lease_seconds integer
)
returns table (
    session_id uuid,
    chunk_index integer,
    owner_id uuid,
    audio_object_path text,
    start_seconds numeric,
    duration_seconds numeric,
    attempt_count integer,
    max_attempts integer,
    language text,
    requested_model text,
    previous_text text
)
language plpgsql
set search_path to 'public', 'pg_temp'
as $function$
declare
    c public.live_chunks%rowtype;
begin
    update public.live_chunks
       set status = 'queued', locked_by = null, locked_until = null, updated_at = now()
     where status = 'processing' and locked_until < now();

    select lc.* into c
      from public.live_chunks lc
     where lc.status = 'queued'
       and lc.available_at <= now()
       and (
            lc.chunk_index = 0
            or exists (
                select 1 from public.live_chunks p
                 where p.session_id = lc.session_id
                   and p.chunk_index = lc.chunk_index - 1
                   and p.status in ('succeeded', 'failed')
            )
       )
     order by lc.created_at, lc.chunk_index
     for update of lc skip locked
     limit 1;

    if not found then
        return;
    end if;

    update public.live_chunks lc
       set status = 'processing',
           locked_by = p_worker_id,
           locked_until = now() + make_interval(secs => p_lease_seconds),
           attempt_count = lc.attempt_count + 1,
           updated_at = now()
     where lc.session_id = c.session_id and lc.chunk_index = c.chunk_index;

    return query
    select c.session_id,
           c.chunk_index,
           c.owner_id,
           c.audio_object_path,
           c.start_seconds,
           c.duration_seconds,
           c.attempt_count + 1,
           c.max_attempts,
           coalesce(s.language, s.detected_language),
           s.requested_model,
           (select p.text from public.live_chunks p
             where p.session_id = c.session_id
               and p.chunk_index = c.chunk_index - 1
               and p.status = 'succeeded')
      from public.live_sessions s
     where s.id = c.session_id;
end;
$function$;

create or replace function public.renew_live_chunk_lease(
    p_session_id uuid,
    p_chunk_index integer,
    p_worker_id text,
    p_lease_seconds integer
)
returns table(session_id uuid)
language sql
set search_path to 'public', 'pg_temp'
as $function$
    update public.live_chunks lc
       set locked_until = now() + make_interval(secs => p_lease_seconds),
           updated_at = now()
     where lc.session_id = p_session_id
       and lc.chunk_index = p_chunk_index
       and lc.status = 'processing'
       and lc.locked_by = p_worker_id
       and lc.locked_until > now()
    returning lc.session_id;
$function$;

create or replace function public.complete_live_chunk(
    p_session_id uuid,
    p_chunk_index integer,
    p_worker_id text,
    p_text text,
    p_segments jsonb,
    p_language text,
    p_language_probability numeric
)
returns table(session_id uuid)
language plpgsql
set search_path to 'public', 'pg_temp'
as $function$
declare
    done_session uuid;
begin
    update public.live_chunks lc
       set status = 'succeeded',
           text = p_text,
           segments = coalesce(p_segments, '[]'::jsonb),
           language = p_language,
           error_code = null,
           locked_by = null,
           locked_until = null,
           completed_at = now(),
           updated_at = now()
     where lc.session_id = p_session_id
       and lc.chunk_index = p_chunk_index
       and lc.status = 'processing'
       and lc.locked_by = p_worker_id
       and lc.locked_until > now()
    returning lc.session_id into done_session;

    if done_session is null then
        return;
    end if;

    if p_language is not null and coalesce(p_language_probability, 0) >= 0.8 then
        update public.live_sessions s
           set detected_language = p_language, updated_at = now()
         where s.id = p_session_id
           and s.language is null
           and s.detected_language is null;
    end if;

    return query select done_session;
end;
$function$;

create or replace function public.fail_live_chunk(
    p_session_id uuid,
    p_chunk_index integer,
    p_worker_id text,
    p_error_code text,
    p_retryable boolean,
    p_retry_delay_seconds integer
)
returns table(session_id uuid)
language sql
set search_path to 'public', 'pg_temp'
as $function$
    update public.live_chunks lc
       set status = case
               when p_retryable and lc.attempt_count < lc.max_attempts then 'queued'
               else 'failed'
           end,
           error_code = left(p_error_code, 100),
           available_at = case
               when p_retryable and lc.attempt_count < lc.max_attempts
               then now() + make_interval(secs => p_retry_delay_seconds)
               else lc.available_at
           end,
           completed_at = case
               when p_retryable and lc.attempt_count < lc.max_attempts then null
               else now()
           end,
           locked_by = null,
           locked_until = null,
           updated_at = now()
     where lc.session_id = p_session_id
       and lc.chunk_index = p_chunk_index
       and lc.status = 'processing'
       and lc.locked_by = p_worker_id
       and lc.locked_until > now()
    returning lc.session_id;
$function$;

revoke all on function public.claim_live_chunk(text, integer) from public, anon, authenticated;
revoke all on function public.renew_live_chunk_lease(uuid, integer, text, integer) from public, anon, authenticated;
revoke all on function public.complete_live_chunk(uuid, integer, text, text, jsonb, text, numeric) from public, anon, authenticated;
revoke all on function public.fail_live_chunk(uuid, integer, text, text, boolean, integer) from public, anon, authenticated;
grant execute on function public.claim_live_chunk(text, integer) to service_role;
grant execute on function public.renew_live_chunk_lease(uuid, integer, text, integer) to service_role;
grant execute on function public.complete_live_chunk(uuid, integer, text, text, jsonb, text, numeric) to service_role;
grant execute on function public.fail_live_chunk(uuid, integer, text, text, boolean, integer) to service_role;

drop policy if exists live_chunk_audio_upload on storage.objects;
create policy live_chunk_audio_upload
on storage.objects for insert to authenticated
with check (
    bucket_id = 'meeting-audio'
    and (storage.foldername(name))[1] = 'live'
    and (storage.foldername(name))[2] = (select auth.uid())::text
);
