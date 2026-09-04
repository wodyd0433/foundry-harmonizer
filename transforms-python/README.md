# Python Transforms in Foundry

## Overview

Python is the most comprehensive language for authoring data transformations from within Foundry. Python Transforms include support for batch and incremental pipelines, creating and sharing reusable code libraries, and defining data expectations to ensure high quality data pipelines.

To get started, open repo://transforms-python/src/myproject/datasets/examples.py and uncomment the example transform.

## GM OWT Settlement output semantics

`create_owt_settlement_table.py` produces the harmonized GM OWT source consumed by the Automatic Settlement Adapter.

### BOLT Action

BOLT Action compares quarterly baseline v1 with the latest invoice version for two independent Item populations:

- Battery: keyed by VIN + job card date, `source_item_category = BATTERY`
- Dealer: keyed by GM transaction number, `source_item_category = DEALER`

`source_item_category` is an explicit optional source field. Other GM projects remain null, and downstream consumers must not infer it from `claim_pk` text. It describes which Item population a row belongs to; it is **not** a monetary amount category.

BOLT Action has one total amount per Item, so it does not expose E101A's QDAP/LOGISTICS/CRATE/PACK breakdown. E101A monetary components remain in the canonical Adapter's aligned amount-category arrays.

The source preserves VIN where available because removed/unmatched lines have no current Warranty Claim from which the UI can recover vehicle identity. Keep inherited security markings and avoid propagating VIN to unnecessary downstream resources.

## Local Development

It is possible to carry out high-speed, iterative development of Python Transforms locally. To get started, click the "Work locally" button in the top right.

## Unit Testing

Unit testing is supported in Python transforms. Tests can be enabled by applying the `com.palantir.transforms.lang.pytest-defaults` Gradle plugin in the Python project repo://transforms-python/build.gradle file.

## Data Expectations

Data Expectations can be set up in a Python transforms repository. To get started, open the library search panel on the left side of your Code Repository, search for `transforms-expectations`, and click on "Add library" within the library tab.
