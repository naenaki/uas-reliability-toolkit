# Field Return Investigation Procedure

A generic procedure for taking a part removed in the field through investigation to a
documented disposition and, where needed, a corrective action. It matches the data
model the toolkit uses (`data/returns.csv`).

## 1. Lifecycle

```
Removed in field ──► In Transit ──► Received ──► In Analysis ──► Dispositioned
       │                                │              │                │
  symptom, aircraft,              receiving         inspect, test,   finding, failure
  aircraft hours logged           inspection        root cause       mode, root cause,
                                                                     disposition
```

| Status | Entry criteria | Required fields |
|---|---|---|
| In Transit | Part removed and tagged | RMA ID, aircraft, part/serial number, reported symptom, removal date, aircraft hours |
| Received | Part arrives at the analysis bench | Received date |
| In Analysis | Investigation started | — |
| Dispositioned | Finding and disposition decided | Disposition date, finding, failure mode (if confirmed), root-cause category, disposition |

**SLA:** 14 days from removal to disposition. Returns past SLA are reviewed at the
weekly returns stand-up. Aged returns delay the failure-mode data that trend
monitoring depends on.

## 2. Investigation steps

1. **Receiving inspection.** Check the serial against the RMA, photograph as received,
   and note shipping damage separately from field damage.
2. **Reproduce the reported symptom.** Bench test under the conditions reported
   (temperature, load, vibration where possible). Record pass/fail per test step.
3. **If the symptom cannot be reproduced:** run the extended test. If it still passes,
   record the finding as **No Fault Found (NFF)**.
4. **If confirmed:** identify the failure mode (what failed) and work toward the root
   cause (why) using 5-Whys or a fishbone across Design, Manufacturing, Handling/Ops
   and Wear-out.
5. **Check history.** Has this serial been returned before? Is this aircraft a repeat
   reporter? Is the failure mode trending up (see `fleetrel analyze`)?
6. **Disposition** using the table below, then close the record. Run
   `fleetrel validate` before reporting.

## 3. Disposition rules

| Finding / root cause | Disposition | Notes |
|---|---|---|
| NFF, first occurrence for this serial | Return to Stock | After passing the extended test |
| NFF, serial already has 1+ NFF | **Quarantine**, then engineering review | Repeat NFF units are often intermittent faults (rogue units) |
| Confirmed: Wear-out | Scrap or Repair | Repair only if a repair procedure exists and the part is under its life limit |
| Confirmed: Manufacturing | Return to Vendor | Include failure evidence; request supplier corrective action |
| Confirmed: Design | Send to Engineering | Open or link a corrective-action ticket |
| Confirmed: Handling/Ops | Repair or Scrap | Feed back to field ops; check the handling/troubleshooting procedure |

## 4. Escalation triggers

Open a cross-functional investigation (design, maintenance, operations) when any of
these hold:

- A part is **flagged on the watch list**: the recent removal rate is ≥1.5× baseline,
  ≥3 removals, and statistically significant.
- A single failure mode with **safety impact** (e.g. loss of thrust, uncommanded payload
  release) is confirmed even once.
- A part's **NFF rate exceeds 30%** with 3+ NFF returns. Review the field
  troubleshooting procedure, since parts are being swapped that aren't broken.
- A serial is returned **3 or more times**.

## 5. Closing the loop

A corrective action is only complete once the data shows it worked. After the fix
ships, keep the part on watch and confirm its removal rate returns to baseline over
the following 3 months.
