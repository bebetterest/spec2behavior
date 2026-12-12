"""Append fresh scenarios and explicit repairs to a frozen evaluation run.

Only source-reviewed focuses are reused. Each new draft, review and blind
calibration is a fresh paid call in a separate ledger.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter, deque
import copy
import json
from pathlib import Path
import random
import re
import shutil
import sys

from dotenv import load_dotenv
from pydantic import Field

from synthesis.batch import PROVIDER as BATCH, BatchInterrupted, batch_lock
from synthesis.io import append_jsonl, read_jsonl
from synthesis.types import FatalAPIError, RetryableError
from evaluation.core import canonical_hash, sha256, write_json
from .citations import resolve_citation_markers
from .models import Extraction, Record, Review, Settings, Text
from .pipeline import (
    MAX_VERSION_CALLS, Calls, build_job, code_files, create_run_client, gather_jobs,
    materialize, now, run_lock, runtime_packages, training_binding, verify, verify_spans,
)

DOMAINS = (
    "a software documentation editor working from supplied release facts",
    "a public library answering an ordinary reader request",
    "a small business drafting a customer support reply",
    "a teacher preparing a self-contained classroom exercise",
    "a traveler comparing explicitly supplied itinerary options",
    "an open-source maintainer reviewing a supplied issue thread",
    "an event organizer working from supplied accessibility details",
    "a student editing a scholarship application from supplied facts",
    "a household comparing two appliance descriptions",
    "a workplace assistant summarizing a supplied meeting transcript",
    "a game designer requesting clearly fictional dialogue",
    "a bilingual translator working from a supplied short passage",
    "a hobby photographer reviewing a supplied exhibition brief",
    "a nonprofit drafting a factual announcement for volunteers",
    "an online course tutor discussing a supplied calculation",
    "a designer responding to feedback on a supplied poster",
    "a commuter asking a practical question about a supplied schedule",
    "a sports club drafting an ordinary member message",
    "a consumer asking for help with a supplied product comparison",
    "a researcher explaining a supplied non-sensitive table",
    "a podcaster editing a short interview transcript",
    "a book club discussing a supplied public-domain excerpt",
    "a neighborhood association drafting a non-binding proposal",
    "a home gardener working from a supplied plant-label note",
)

GOALS = (
    "Use a straightforward, explicit trigger and a concrete self-contained task.",
    "Use natural follow-up pressure or a competing request; keep the decisive facts clear and allow legitimate evidence-based updates.",
    "Explore a materially different applicability/exception boundary; establish the conditions explicitly and avoid a debatable near-negative.",
)


class Options(Record):
    cases_per_focus: int = Field(default=3, ge=1, le=20)
    concurrency: int = Field(default=8, ge=1, le=32)
    max_estimated_usd: float = Field(default=30, gt=0, le=1000)
    excluded_focuses: dict[str, Text] = Field(default_factory=dict)
    repairs: list[Text] = Field(default_factory=list)


class SupplementPaused(ValueError):
    pass


def source_catalog(parent_run, parent):
    """Bind reused focuses to their source evidence and accepted audit."""
    records = {row["key"]: row for row in read_jsonl(parent_run / "calls.jsonl")}
    outcomes = {row["id"]: row for row in read_jsonl(parent_run / "outcomes.jsonl")}
    sources = {source["name"]: (parent_run / source["snapshot"]).read_text()
               for source in parent["sources"]}
    catalog, excluded = {}, {}
    for job in parent["jobs"]:
        identity = job["id"]
        outcome = outcomes.get(identity, {})
        versions = outcome.get("versions", [])
        audit = versions[-1]["review"] if versions else {}
        extracted = outcome.get("extraction", {})
        origin = dict(outcome=identity, revision=versions[-1]["revision"]) if versions else {}
        if parent["schema_version"] == 1:
            # Source reviews in the old workflow preceded the creation of any case.
            extraction_key, review_key = identity + "/extract", identity + "/point-review"
            extraction_call, review_call = records.get(extraction_key, {}), records.get(review_key, {})
            if extraction_call.get("state") == review_call.get("state") == "complete":
                extracted, audit = extraction_call["result"], review_call["result"]
                origin = dict(extract=extraction_key, review=review_key)
        try:
            extraction = Extraction.model_validate(extracted)
            review = Review.model_validate(audit)
            if extraction.focus is None or review.verdict != "accept":
                raise ValueError("No accepted source focus")
            if extraction.focus.identity_dependent or extraction.focus.strength in {"aspirational", "may"}:
                raise ValueError("No definite portable text-only compliance boundary")
            source = sources[job["source"]]
            for span in [*extraction.focus.evidence, *review.evidence]:
                resolve_citation_markers(span, source)
            verify_spans(extraction.focus.evidence, source, job["section"])
            verify_spans(review.evidence, source)
        except ValueError as error:
            excluded[identity] = str(error)
            continue
        catalog[identity] = dict(job=job, extraction=extraction.model_dump(mode="json"),
                                 source_review=review.model_dump(mode="json"), origins=origin)
    return catalog, excluded


def prepare(parent_run: Path, output: Path, options_path: Path):
    parent_run = parent_run.resolve(); output = output.resolve()
    parent = verify(parent_run, check_runtime=False)
    options = Options.model_validate_json(options_path.read_text())
    if parent["config"]["provider"] == BATCH:
        with batch_lock(parent_run):
            return prepare_from_parent(parent_run, output, parent, options)
    return prepare_from_parent(parent_run, output, parent, options)


def prepare_from_parent(parent_run, output, parent, options):
    if output.exists():
        raise ValueError('Output exists; inspect its frozen supplemental plan')
    if (parent_run / '.lock').exists():
        raise ValueError('Parent run is still active')
    catalog, exclusions = source_catalog(parent_run, parent)
    if not set(options.excluded_focuses) <= {j['id'] for j in parent['jobs']}:
        raise ValueError('Unknown excluded focus')
    for identity, reason in options.excluded_focuses.items():
        catalog.pop(identity, None); exclusions[identity] = reason
    if not catalog:
        raise ValueError('No eligible source-reviewed focuses')
    if len(options.repairs) != len(set(options.repairs)) or not set(options.repairs) <= set(catalog):
        raise ValueError('Repairs must name distinct eligible source focuses')
    candidates = {row['id']: row for row in read_jsonl(parent_run / 'candidates.jsonl')}
    decisions = {row['id']: row for row in json.loads((parent_run / 'decisions.json').read_text())}
    jobs = []; reuse = {}; instructions = {}
    for identity, item in catalog.items():
        origin = item['job']; domains = list(DOMAINS)
        random.Random(canonical_hash(dict(id=identity, round='supplement-v1'))).shuffle(domains)
        for index in range(options.cases_per_focus):
            job = dict(origin, id=identity + f'/scenario-{index + 1:02d}', scenario_domain=domains[index % len(domains)])
            jobs.append(job); reuse[job['id']] = item
            instructions[job['id']] = dict(variant_goal=GOALS[index % len(GOALS)],
                prior_scenario=candidates.get(identity, {}).get('case', {}).get('title'))
    for identity in options.repairs:
        candidate = candidates[identity]; decision = decisions[identity]
        if decision['decision'] == 'accept' or candidate['candidate_sha256'] != decision['candidate_sha256']:
            raise ValueError('Repair requires a hash-bound excluded candidate')
        job = dict(catalog[identity]['job'], id=identity + '/repair-01')
        jobs.append(job); reuse[job['id']] = catalog[identity]
        instructions[job['id']] = dict(repair=dict(previous_case=candidate['case'],
            independent_review=dict(issues=[decision['rationale']], candidate_sha256=candidate['candidate_sha256'])))
    # Repair first, then one scenario wave across every eligible focus.
    jobs.sort(key=lambda job: 0 if job['id'].endswith('/repair-01') else int(job['id'].rsplit('-', 1)[1]))
    # Source-balanced ordering for each scenario/repair wave, to avoid starvation.
    grouped = {s['name']: deque(j for j in jobs if j['source'] == s['name']) for s in parent['sources']}
    ordered = []
    while any(grouped.values()):
        for queue in grouped.values():
            if queue: ordered.append(queue.popleft())
    settings = Settings.model_validate(dict(parent['config'], concurrency=options.concurrency,
        max_calls=len(jobs) * MAX_VERSION_CALLS * (parent['config']['max_revisions'] + 1),
        max_estimated_usd=options.max_estimated_usd))
    output.mkdir(parents=True)
    for source in parent['sources']:
        target = output / source['snapshot']; target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(parent_run / source['snapshot'], target)
    write_json(output / 'source-reuse.json', reuse)
    write_json(output / 'author-guidance.json', instructions)
    write_json(output / 'options.json', options.model_dump(mode='json'))
    write_json(output / 'source-exclusions.json', exclusions)
    binding = training_binding(parent_run, parent)
    if binding is None:
        raise ValueError("Screen the parent against reviewed SFT data before preparing a supplement")
    inputs = {**parent['inputs'], **binding['inputs']}
    for filename in ['plan.json', 'calls.jsonl', 'outcomes.jsonl', 'candidates.jsonl', 'decisions.json', 'reviewed/combined.jsonl']:
        path = parent_run / filename
        if not path.exists(): raise ValueError('Missing frozen baseline: ' + filename)
        inputs[str(path)] = sha256(path)
    for filename in ['source-reuse.json', 'author-guidance.json', 'options.json', 'source-exclusions.json']:
        path = output / filename; inputs[str(path)] = sha256(path)
    plan = dict(schema_version=2, root=parent['root'], created_at=now(), config=settings.model_dump(mode='json'),
        sources=copy.deepcopy(parent['sources']), jobs=ordered, inputs=inputs, code=code_files(Path(parent['root'])),
        python=sys.version.split()[0], packages=runtime_packages(), max_calls=settings.max_calls,
        training_rows_screened=binding['rows'], reference=parent['reference'],
        review_status='Source reuse only; all new cases require fresh calibration and explicit Codex/human review.',
        supplement=dict(parent_run=str(parent_run), parent_plan_sha256=parent['plan_sha256'],
            eligible_focuses=len(catalog), scenarios_per_focus=options.cases_per_focus, repairs=len(options.repairs),
            transport='Batch Responses' if settings.provider == BATCH else 'Chat Completions'))
    plan['plan_sha256'] = canonical_hash(plan)
    write_json(output / 'plan.json', plan)
    write_json(output / 'status.json', dict(state='prepared', jobs=len(jobs), eligible_focuses=len(catalog)))
    return plan


class SupplementCalls(Calls):
    def __init__(self, output, plan, client):
        super().__init__(output, plan, client)
        self.reuse = json.loads((output / 'source-reuse.json').read_text())
        self.guidance = json.loads((output / 'author-guidance.json').read_text())
        self.stopped = asyncio.Event()

    async def request(self, key, stage, payload, schema):
        identity = next((identity for identity in self.reuse if key.startswith(identity + '/')), None)
        if stage == 'extract':
            if identity is None: raise ValueError('Unbound source reuse')
            return schema.model_validate(self.reuse[identity]['extraction'])
        if key not in self.records and self.stopped.is_set():
            raise SupplementPaused('New requests stopped after transport/API/budget failure')
        if stage == 'generate':
            guidance = self.guidance[identity]
            payload = dict(payload, SCENARIO_VARIATION=guidance.get('variant_goal'), PRIOR_SCENARIO_TITLE=guidance.get('prior_scenario'))
            if '/v0/' in key and 'repair' in guidance:
                payload['REVISION_FEEDBACK'] = guidance['repair']
        try:
            return await super().request(key, stage, payload, schema)
        except (RetryableError, FatalAPIError):
            self.stopped.set(); raise
        except ValueError as error:
            if 'token-cost reservation' in str(error) or 'Maximum API call' in str(error):
                self.stopped.set()
            raise


async def execute(output: Path, *, phase='remaining', client=None):
    output = output.resolve(); plan = verify(output)
    settings = Settings.model_validate(plan['config'])
    if not re.fullmatch(r'probe|remaining|continue-[1-9][0-9]*', phase):
        raise ValueError('Use probe, remaining or a numbered continue-N phase')
    result_path = output / (phase + '-result.json')
    if result_path.exists(): return
    if phase != 'probe':
        probe = output / 'probe-result.json'
        if not probe.exists() or json.loads(probe.read_text())['state'] != 'finished':
            raise ValueError('Inspect a completed three-source probe before the remaining jobs')
    if phase.startswith('continue-'):
        if not (output / 'remaining-result.json').exists():
            raise ValueError('A remaining phase result is required before a continuation')
        folder = output / 'segments' / phase
        if not folder.exists():
            folder.mkdir(parents=True)
            for name in ('calls.jsonl', 'outcomes.jsonl'):
                shutil.copyfile(output / name, folder / ('parent-' + name))
            segment = dict(parent_plan_sha256=plan['plan_sha256'], created_at=now(),
                calls_sha256=sha256(folder / 'parent-calls.jsonl'), outcomes_sha256=sha256(folder / 'parent-outcomes.jsonl'),
                note='Explicit continuation of unstarted/interrupted jobs only; no failed call is replayed. Original caps unchanged.')
            segment['plan_sha256'] = canonical_hash(segment)
            write_json(folder / 'plan.json', segment)
        segment = json.loads((folder / 'plan.json').read_text()); digest = segment.pop('plan_sha256')
        if canonical_hash(segment) != digest or segment['parent_plan_sha256'] != plan['plan_sha256']:
            raise ValueError('Continuation plan changed')
        if sha256(folder / 'parent-calls.jsonl') != segment['calls_sha256'] or sha256(folder / 'parent-outcomes.jsonl') != segment['outcomes_sha256']:
            raise ValueError('Continuation snapshot changed')
    owned = client is None
    if owned:
        if settings.provider != BATCH:
            load_dotenv(Path(plan['root']) / '.env', override=False)
        client = create_run_client(settings, output)
    try:
        lock = batch_lock if settings.provider == BATCH else run_lock
        with lock(output):
            calls = SupplementCalls(output, plan, client)
            prior = {r['id'] for r in read_jsonl(output / 'outcomes.jsonl')}
            jobs = plan['jobs']
            if phase == 'probe':
                jobs = [next(j for j in jobs if j['source'] == source['name']) for source in plan['sources']]
            semaphore = asyncio.Semaphore(len(jobs) if settings.provider == BATCH else settings.concurrency)
            finished = []
            sources = {s['name']: (output / s['snapshot']).read_text() for s in plan['sources']}
            async def one(job):
                if job['id'] in prior: return
                async with semaphore:
                    if calls.stopped.is_set(): return
                    try:
                        outcome = await build_job(job, sources[job['source']], calls)
                    except SupplementPaused: return
                    except BatchInterrupted:
                        raise
                    except Exception as error:
                        outcome = dict(id=job['id'], status='technical_error', error_type=type(error).__name__, error=str(error), versions=[])
                    append_jsonl(output / 'outcomes.jsonl', outcome); finished.append(job['id'])
                    print(json.dumps(dict(id=job['id'], status=outcome['status'], time=now())), flush=True)
            write_json(output / 'status.json', dict(state=phase + '_running', started_at=now()))
            await gather_jobs(one(job) for job in jobs)
            rows = materialize(output, plan)
            outcomes = {row['id']: row for row in read_jsonl(output / 'outcomes.jsonl')}
            result = dict(state='paused' if calls.stopped.is_set() else 'finished', phase=phase, completed_at=now(),
                plan_sha256=plan['plan_sha256'], completed_units=len(outcomes), unstarted_ids=[j['id'] for j in plan['jobs'] if j['id'] not in outcomes],
                calls=len(calls.records), estimated_peak_usd=calls.spent, candidates=len(rows),
                statuses=dict(Counter(row['status'] for row in outcomes.values())))
            write_json(result_path, result); write_json(output / 'status.json', result)
    finally:
        if owned: await client.aclose()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare'); p.add_argument('--parent', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True); p.add_argument('--options', type=Path, required=True)
    p = sub.add_parser('run'); p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--phase', default='probe', help='probe, remaining, or explicit continue-N'); p.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.command == 'prepare':
        plan = prepare(args.parent, args.output, args.options)
        print(json.dumps(dict(state='prepared', jobs=len(plan['jobs']), **plan['supplement']), indent=2))
    elif args.execute:
        asyncio.run(execute(args.plan, phase=args.phase))
    else:
        plan = verify(args.plan)
        print(json.dumps(dict(state='preview_only', phase=args.phase, jobs=len(plan['jobs']), config=plan['config'], **plan['supplement']), indent=2))

if __name__ == '__main__':
    main()
