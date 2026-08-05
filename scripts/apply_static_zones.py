#!/usr/bin/env python3
"""
apply_static_zones.py
======================
Because the camera is fixed, the water_dish and hide_entrance boxes sit in
almost the exact same spot in nearly every frame. Rather than redrawing
those 5 boxes by hand on all ~807 images, this script:

  1. Reads the boxes you already drew on ONE fully-labeled "template" image
  2. Keeps only the static ones (water_dish, hide_entrance) - drops any
     lizard box, since that's the one thing that actually varies per frame
  3. Pushes those boxes as PREDICTIONS to every other task in the project

Predictions show up pre-drawn when you open each image in Label Studio.
You check they still line up (they should, since the camera hasn't moved),
draw the lizard box if he's visible, then submit. That turns ~5 manual
boxes per image into ~1.

IMPORTANT - test before running on everything
-----------------------------------------------
Always run with --dry-run first to see what WOULD happen without changing
anything. Then run with --limit 5 against a handful of real tasks and check
them in the Label Studio UI before removing --limit and running against
the whole project. If the coordinates are wrong, you want to find out on
5 images, not 807.

Usage
-----
    # 1. See what would be sent, change nothing
    python3 apply_static_zones.py --url http://10.0.0.146:8080 --token TOKEN \
        --project 1 --template-task 1 --dry-run

    # 2. Try it for real on just 5 tasks, then check them in the browser
    python3 apply_static_zones.py --url http://10.0.0.146:8080 --token TOKEN \
        --project 1 --template-task 1 --limit 5

    # 3. Once confirmed correct, run against everything
    python3 apply_static_zones.py --url http://10.0.0.146:8080 --token TOKEN \
        --project 1 --template-task 1

Getting the values above
-------------------------
  --token         : Label Studio -> click your avatar (top right) ->
                     Account & Settings -> Access Token
  --project       : the number in the URL when viewing your project,
                     e.g. .../projects/1/data -> 1
  --template-task : the task ID (ID column in the Data Manager) of the
                     ONE image where you've already correctly boxed all
                     4 hide entrances + the water dish
"""

import argparse
import sys

import requests


def get_template_regions(base_url, token, task_id, debug=False):
    """Fetch annotations for the template task, return only the static
    (non-lizard) regions from the most recent annotation."""
    resp = requests.get(
        f"{base_url}/api/tasks/{task_id}/annotations/",
        headers={"Authorization": f"Token {token}"},
    )
    resp.raise_for_status()
    annotations = resp.json()

    if debug:
        print("DEBUG raw annotations response:", annotations)

    if not annotations:
        print(f"ERROR: task {task_id} has no annotations yet. Label it fully first.",
              file=sys.stderr)
        sys.exit(1)

    result = annotations[-1]["result"]

    static_regions = []
    for region in result:
        labels = region.get("value", {}).get("rectanglelabels", [])
        if labels and labels[0] != "lizard":
            static_regions.append(region)

    if not static_regions:
        print("ERROR: no water_dish/hide_entrance boxes found on the template task.",
              file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(static_regions)} static region(s) on template task {task_id}:")
    for r in static_regions:
        print(f"  - {r['value']['rectanglelabels'][0]}")

    return static_regions


def get_all_task_ids(base_url, token, project_id, debug=False):
    """Paginate through /api/tasks/ for this project and collect all IDs."""
    task_ids = []
    page = 1
    page_size = 100
    while True:
        resp = requests.get(
            f"{base_url}/api/tasks/",
            headers={"Authorization": f"Token {token}"},
            params={"project": project_id, "page": page, "page_size": page_size},
        )
        resp.raise_for_status()
        data = resp.json()
        if debug and page == 1:
            print("DEBUG raw task list response (page 1):", data)

        results = data.get("tasks", data.get("results", []))
        if not results:
            break
        task_ids.extend(t["id"] for t in results)
        if len(results) < page_size:
            break
        page += 1
    return task_ids


def push_prediction(base_url, token, task_id, regions):
    resp = requests.post(
        f"{base_url}/api/predictions/",
        headers={"Authorization": f"Token {token}"},
        json={
            "task": task_id,
            "result": regions,
            "model_version": "fixed_zones_v1",
        },
    )
    resp.raise_for_status()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", required=True, help="Label Studio base URL, e.g. http://10.0.0.146:8080")
    parser.add_argument("--token", required=True, help="Your Label Studio API access token")
    parser.add_argument("--project", required=True, type=int, help="Project ID")
    parser.add_argument("--template-task", required=True, type=int,
                         help="Task ID of the image you already fully labeled")
    parser.add_argument("--dry-run", action="store_true",
                         help="Print what would happen without sending anything")
    parser.add_argument("--limit", type=int, default=None,
                         help="Only apply to the first N tasks (for testing)")
    parser.add_argument("--debug", action="store_true", help="Print raw API responses")
    args = parser.parse_args()

    base_url = args.url.rstrip("/")

    static_regions = get_template_regions(base_url, args.token, args.template_task, args.debug)

    print("\nFetching all task IDs in the project...")
    task_ids = get_all_task_ids(base_url, args.token, args.project, args.debug)
    print(f"Found {len(task_ids)} total tasks.")

    target_ids = [t for t in task_ids if t != args.template_task]
    if args.limit:
        target_ids = target_ids[:args.limit]

    print(f"{'Would apply' if args.dry_run else 'Applying'} static zones to "
          f"{len(target_ids)} task(s) (skipping the template)...\n")

    if args.dry_run:
        print(f"First few target task IDs: {target_ids[:10]}")
        print("Dry run - nothing was sent. Remove --dry-run to actually push predictions.")
        return

    failures = []
    for i, task_id in enumerate(target_ids, 1):
        try:
            push_prediction(base_url, args.token, task_id, static_regions)
        except requests.HTTPError as e:
            print(f"  task {task_id}: FAILED ({e})")
            failures.append(task_id)
            continue
        if i % 50 == 0 or i == len(target_ids):
            print(f"  {i}/{len(target_ids)} done")

    print(f"\nDone. {len(target_ids) - len(failures)} succeeded, {len(failures)} failed.")
    if failures:
        print(f"Failed task IDs: {failures}")
    print("Open a task in Label Studio - the water_dish and hide_entrance boxes")
    print("should already be drawn. Add the lizard box if visible, then submit.")


if __name__ == "__main__":
    main()