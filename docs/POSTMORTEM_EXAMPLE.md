# Postmortem example: unpaid search spend during a smoke test

This is a sanitised write-up of a real incident on the private tree. Names, keys and host details are omitted.

## Summary

A `.env` file containing a paid search API key was present in the working directory. A smoke test ran the
discover command with no mode flag. The process loaded the key from `.env` and issued live searches
(the default cap was 5) before the operator stopped it. Downloaded files were kept aside, unscored.

## Impact

- A small number of paid API searches were spent without approval
- No production render outage
- No key was printed or committed

## Timeline

1. `.env` created on the VM for later approved use
2. Operator ran `discover` with no `--live` / `--fixture` flag as a CLI smoke test
3. `load_dotenv()` supplied the key; live searches started
4. Process killed; leftover downloads moved out of the candidate index

## Root cause

The command treated "no flag" as permission to go live, and it read `.env` even for a dry smoke test.

## Fix

- `discover` refuses to run without `--live` or `--fixture`
- `.env` is read only when `--live` is given
- Tests use fixtures and fakes only
- CI adds secret scanning so a key is less likely to land in Git

## What Level 2 should check next time

- Confirm the command's safe default before a smoke test
- Confirm whether `.env` is loaded on that path
- Cap and log any paid API
- Keep the incident note with the fix, not only in chat
