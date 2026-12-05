import threading

import pytest

from models.errors import JobLeaseLost, ProcessingError
from worker.lease import LeaseHeartbeat
from worker.queue_worker import LeasePolicy, QueueWorker


class Job:
    job_id = "j1"


class FakeQueue:
    def __init__(self, job=Job, complete_error=None, renew_error=None):
        self.job, self.complete_error, self.renew_error = job, complete_error, renew_error
        self.events, self.renewed = [], threading.Event()

    def claim_next(self, worker_id, lease_seconds):
        job, self.job = self.job, None
        return job() if job else None

    def renew_lease(self, job, worker_id, lease_seconds):
        self.renewed.set()
        if self.renew_error:
            raise self.renew_error

    def complete(self, job, worker_id, result):
        self.events.append(("complete", result))
        if self.complete_error:
            raise self.complete_error

    def fail(self, job, worker_id, code, retryable, delay):
        self.events.append(("fail", code, retryable, delay))


class Proc:
    def __init__(self, result=None, error=None, wait_for=None):
        self.result, self.error, self.wait_for = result, error, wait_for

    def process(self, job):
        if self.wait_for:
            assert self.wait_for.wait(2)
        if self.error:
            raise self.error
        return self.result


POLICY = LeasePolicy(lease_seconds=10, heartbeat_seconds=1, retry_delay_seconds=7)


def test_policy_validation():
    with pytest.raises(ValueError):
        LeasePolicy(5, 5, 0)


def test_idle_queue_returns_false():
    assert QueueWorker("t", FakeQueue(job=None), Proc(), POLICY).run_once() is False


def test_success_completes():
    q = FakeQueue()
    assert QueueWorker("t", q, Proc(result="R"), POLICY).run_once() is True
    assert q.events == [("complete", "R")]


def test_processing_error_keeps_code_and_retryability():
    q = FakeQueue()
    QueueWorker("t", q, Proc(error=ProcessingError("BAD", retryable=True)), POLICY).run_once()
    assert q.events == [("fail", "BAD", True, 7)]


def test_unexpected_error_is_retryable_generic_code():
    q = FakeQueue()
    QueueWorker("t", q, Proc(error=RuntimeError("boom")), POLICY).run_once()
    assert q.events == [("fail", "WORKER_UNEXPECTED_ERROR", True, 7)]


def test_lease_expiry_while_saving_is_swallowed():
    q = FakeQueue(complete_error=JobLeaseLost("x"))
    assert QueueWorker("t", q, Proc(result=1), POLICY).run_once() is True


def test_lost_lease_during_processing_skips_outcome():
    q = FakeQueue(renew_error=JobLeaseLost("gone"))
    release = threading.Event()
    policy = LeasePolicy(10, 1, 0)
    worker = QueueWorker("t", q, Proc(result=1, wait_for=release), policy)
    # Heartbeat fires after 1s; release processing only once it has reported the loss.
    threading.Timer(1.3, release.set).start()
    assert worker.run_once() is True
    assert q.events == []


def test_transient_renew_failure_does_not_discard_result():
    q = FakeQueue(renew_error=ConnectionError("blip"))
    release = threading.Event()
    threading.Timer(1.3, release.set).start()
    QueueWorker("t", q, Proc(result="R", wait_for=release), POLICY).run_once()
    assert q.renewed.is_set()
    assert q.events == [("complete", "R")]


def test_heartbeat_marks_lost_only_for_lease_loss():
    calls = []

    def renew():
        calls.append(1)
        raise JobLeaseLost("x")

    with LeaseHeartbeat(renew, 0.05, "t") as hb:
        for _ in range(100):
            if hb.lost:
                break
            threading.Event().wait(0.02)
    assert hb.lost and len(calls) == 1


# ---- riding out network failures while saving the outcome -----------------------------------------

import logging  # noqa: E402

import httpx  # noqa: E402

from worker.queue_worker import DELIVERY_RETRY_DELAYS, is_transient  # noqa: E402


class FlakyQueue(FakeQueue):
    """Fails the first `failures` save attempts with `error`, then works."""

    def __init__(self, failures, error, **kw):
        super().__init__(**kw)
        self.failures, self.error, self.attempts = failures, error, 0

    def _flaky(self):
        self.attempts += 1
        if self.attempts <= self.failures:
            raise self.error

    def complete(self, job, worker_id, result):
        self._flaky()
        super().complete(job, worker_id, result)

    def fail(self, job, worker_id, code, retryable, delay):
        self._flaky()
        super().fail(job, worker_id, code, retryable, delay)


def dns_error():
    return httpx.ConnectError("[Errno 11001] getaddrinfo failed")


def make_worker(queue, proc, sleeps, delays=(1, 2, 3)):
    return QueueWorker("t", queue, proc, POLICY, delivery_delays=delays, sleep=sleeps.append)


def test_a_dns_blip_while_saving_a_finished_job_is_retried_not_lost(caplog):
    """The 11:44 failure in the agent log: notes were generated, then 'getaddrinfo failed' on complete."""
    q, sleeps = FlakyQueue(2, dns_error()), []
    with caplog.at_level(logging.INFO):
        assert make_worker(q, Proc(result="NOTES"), sleeps).run_once() is True
    assert q.events == [("complete", "NOTES")]  # saved exactly once, after two failures
    assert sleeps == [1, 2]
    assert "completed job" in caplog.text and "retrying in" in caplog.text


def test_failures_are_reported_with_the_same_resilience():
    q, sleeps = FlakyQueue(1, httpx.ReadTimeout("slow")), []
    make_worker(q, Proc(error=ProcessingError("BAD", retryable=True)), sleeps).run_once()
    assert q.events == [("fail", "BAD", True, POLICY.retry_delay_seconds)] and sleeps == [1]


def test_the_failure_is_logged_once_however_many_retries(caplog):
    q = FlakyQueue(3, dns_error())
    with caplog.at_level(logging.WARNING):
        make_worker(q, Proc(error=ProcessingError("BAD", retryable=True)), []).run_once()
    assert caplog.text.count("job j1 failed: BAD") == 1


def test_giving_up_is_logged_clearly_and_does_not_raise(caplog):
    q, sleeps = FlakyQueue(99, dns_error()), []
    with caplog.at_level(logging.ERROR):
        assert make_worker(q, Proc(result="R"), sleeps).run_once() is True
    assert sleeps == [1, 2, 3] and q.attempts == 4 and q.events == []
    assert "could not save the outcome" in caplog.text and "lease expires" in caplog.text


def test_server_errors_retry_but_client_errors_do_not():
    def status(code):
        request = httpx.Request("POST", "https://x.supabase.co/rest/v1/rpc/f")
        return httpx.HTTPStatusError("e", request=request, response=httpx.Response(code, request=request))

    assert is_transient(status(503)) and is_transient(status(429)) and is_transient(status(408))
    assert not is_transient(status(400)) and not is_transient(status(404))
    assert is_transient(httpx.ConnectError("x")) and is_transient(httpx.ReadTimeout("x"))
    assert not is_transient(ValueError("bug")) and not is_transient(RuntimeError("x"))

    sleeps = []
    q = FlakyQueue(1, status(400))
    with pytest.raises(httpx.HTTPStatusError):  # a bad request will not fix itself; surface it
        make_worker(q, Proc(result="R"), sleeps).run_once()
    assert sleeps == []


def test_a_lost_lease_during_retries_stops_quietly(caplog):
    q = FlakyQueue(1, dns_error(), complete_error=None)
    original = q.complete

    def complete(job, worker_id, result):
        if q.attempts >= 1:
            raise JobLeaseLost("gone")
        original(job, worker_id, result)

    q.complete = complete
    with caplog.at_level(logging.ERROR):
        make_worker(q, Proc(result="R"), []).run_once()
    assert q.events == [] and "expired before its outcome was saved" in caplog.text


def test_the_lease_is_renewed_while_retrying(tmp_path):
    """Retries must not let the lease lapse (heartbeat spans delivery)."""
    q = FlakyQueue(1, dns_error())
    renewals = []
    q.renew_lease = lambda job, worker_id, lease_seconds: renewals.append(1)
    policy = LeasePolicy(lease_seconds=5, heartbeat_seconds=1, retry_delay_seconds=1)
    import time

    worker = QueueWorker("t", q, Proc(result="R"), policy, delivery_delays=(1.3,), sleep=time.sleep)
    worker.run_once()
    assert q.events == [("complete", "R")] and len(renewals) >= 1


def test_default_delays_fit_inside_the_default_lease():
    assert sum(DELIVERY_RETRY_DELAYS) < 300
