import hashlib
import json

from myproject.schemas.billing_entry import BillingEntry
from myproject.schemas.claim_attachment import ClaimAttachment
from myproject.schemas.claim_extra_item import ClaimExtraItem
from myproject.schemas.claim_labor_item import ClaimLaborItem
from myproject.schemas.claim_part_item import ClaimPartItem
from myproject.schemas.customer import Customer
from myproject.schemas.dtc import Dtc
from myproject.schemas.dtc_code import DtcCode
from myproject.schemas.invoice import (
    Invoice,
    InvoiceClaimLink,
    InvoiceProjectLink,
    InvoiceValidationAggregate,
)
from myproject.schemas.master_table import MasterTable
from myproject.schemas.project import Project
from myproject.schemas.repair_event import RepairEvent
from myproject.schemas.vehicle import Vehicle
from myproject.schemas.vehicle_repair_history import VehicleRepairHistory
from myproject.schemas.vehicle_report import VehicleReport
from myproject.schemas.warranty_claim import WarrantyClaim


SCHEMA_CLASSES = {
    cls.__name__: cls
    for cls in (
        Customer,
        BillingEntry,
        Dtc,
        DtcCode,
        RepairEvent,
        VehicleRepairHistory,
        ClaimLaborItem,
        Vehicle,
        Invoice,
        InvoiceProjectLink,
        InvoiceClaimLink,
        MasterTable,
        ClaimPartItem,
        Project,
        VehicleReport,
        ClaimExtraItem,
        ClaimAttachment,
        WarrantyClaim,
    )
}

EXPECTED_SCHEMA_DIGESTS = {
    "BillingEntry": "c3de65c033a3911291ee6d69b914fc721802c5c22e2866ed8af91d8fa6b1c3f3",
    "Customer": "507360c24b119c82a5f9cc191fe1c93f376aaf655a07839a7183fb82818f9abd",
    "Dtc": "04e60ce4a0b5e2f61d041e7a32bba1a5bd6674cb8363866e98ce43f14d43ff48",
    "DtcCode": "201f2ce183cb3202ae2fdc22ef698c3a44cba84faeeeeab2f20845e038291de3",
    "RepairEvent": "157e32757b035e9ef274a930bd9c3e783bbd6cb7e395613ca674a0e1a078bbb3",
    "VehicleRepairHistory": "39677e9757f1dc7333c73f6f0479ab42dfa26fa9bd5b0aa6077907c94a823ad6",
    "ClaimLaborItem": "7a38d33f6829027ef7c8acc8145ff9c780827b7ec1f89d82cf84e99eef9eefc4",
    "Vehicle": "3ae58cb43392fd716453143c54dcf91de0871c58e41121af5a942831e44152dc",
    "Invoice": "535b7e4d854b9cb9252f4eab8de0b7a1ec490d830daaf11af5ed8a7251dc2193",
    "InvoiceProjectLink": "4edcfe5768759acf67e92920b9036fa7c69ed7e11c843d5496a93ecf04a7cf9b",
    "InvoiceClaimLink": "19ff69f6bc53cdec2f57a0e5d4357799cffc2d788dc1df005a7019fdbddb8f52",
    "MasterTable": "8e63d6243ce87a0c685f1f1f735e90c8a3d5cce864f03df448d37a15715d807f",
    "ClaimPartItem": "97376be1b632d3dbd4f4d6cf0fe7cf375224dca6c90001d009b210f7431ee70c",
    "Project": "8c3c590595970aaf4da7c1af02672eda676e116db2ff437fa214312b59735628",
    "VehicleReport": "74cd16584d2a3511322a08b461a0c624521532bbd38d7dbdcbfc289fdc8d874c",
    "ClaimExtraItem": "315d22266e7f263dc447f968416aa4d3f1e2a9165cb5560db1b664c71ac363ff",
    "ClaimAttachment": "ce77c935a75912e6f24d18482c332b3f04af74134d6912201c3a02986c0f45d1",
    "WarrantyClaim": "6afed934d006b6b9f08932029ad1e22a7699671bc204c1fd1f776bcd4b722564",
}

PRIMARY_KEYS = {
    BillingEntry: "billing_pk",
    ClaimAttachment: "claim_attachment_pk",
    ClaimExtraItem: "claim_extra_item_pk",
    ClaimLaborItem: "claim_labor_item_pk",
    ClaimPartItem: "claim_part_item_pk",
    Dtc: "dtc_pk",
    DtcCode: "code_short",
    Invoice: "invoice_pk",
    InvoiceClaimLink: "claim_pk",
    InvoiceValidationAggregate: "invoice_pk",
    Project: "project_pk",
    RepairEvent: "repair_event_pk",
    Vehicle: "vin",
    VehicleRepairHistory: "vehicle_repair_history_pk",
    VehicleReport: "vehicle_report_pk",
    WarrantyClaim: "claim_pk",
}

CHECK_CLASSES = (
    BillingEntry,
    ClaimAttachment,
    ClaimExtraItem,
    ClaimLaborItem,
    ClaimPartItem,
    Dtc,
    DtcCode,
    Invoice,
    InvoiceValidationAggregate,
    InvoiceProjectLink,
    InvoiceClaimLink,
    MasterTable,
    Project,
    RepairEvent,
    Vehicle,
    VehicleRepairHistory,
    VehicleReport,
    WarrantyClaim,
)

EXPECTED_CHECKS = {
    BillingEntry: (
        ("Primary key", "FAIL"),
        ("Schema", "FAIL"),
        ("Billing round must be greater than 0", "FAIL"),
        ("Entry type must be valid", "FAIL"),
        ("Status must be valid", "FAIL"),
        ("Billing title not null", "FAIL"),
        ("Claim ID not null", "FAIL"),
        ("VIN not null", "FAIL"),
        ("Invoice PK not null", "FAIL"),
        ("Created at not null", "FAIL"),
        ("Created by not null", "FAIL"),
    ),
    ClaimAttachment: (
        ("Primary key", "FAIL"),
        ("Filename not null", "WARN"),
        ("Media reference not null", "WARN"),
        ("Source not null", "FAIL"),
    ),
    ClaimExtraItem: (
        ("Primary key", "FAIL"),
        ("Schema", "FAIL"),
        ("extra_code not null", "FAIL"),
    ),
    ClaimLaborItem: (
        ("Primary key", "FAIL"),
        ("Schema", "FAIL"),
        ("labor_code not null", "FAIL"),
    ),
    ClaimPartItem: (("Primary key", "FAIL"), ("Schema", "FAIL")),
    Dtc: (("Primary key", "FAIL"), ("Schema", "FAIL")),
    DtcCode: (("Primary key", "FAIL"), ("Schema", "FAIL")),
    Invoice: (("Primary key", "FAIL"), ("Schema", "FAIL")),
    InvoiceValidationAggregate: (
        ("Primary key on invoice_pk", "FAIL"),
        ("repair_event_count non-negative", "WARN"),
        ("contestable_cost_ratio <= 1", "WARN"),
        ("total_contestable_cost non-negative", "WARN"),
        ("contestable_cost_critical non-negative", "WARN"),
        ("claim contestable ratio critical <= 1.0", "WARN"),
        ("claim contestable ratio warning <= 1.0", "WARN"),
        ("total contestable <= total claim TF cost", "WARN"),
    ),
    InvoiceProjectLink: (("InvoiceProjectLink Schema", "FAIL"),),
    InvoiceClaimLink: (("Primary key on claim_pk", "FAIL"),),
    MasterTable: (
        ("Schema", "FAIL"),
        ("Country ISO alpha2 must be null or valid", "WARN"),
    ),
    Project: (("Primary key", "FAIL"), ("Schema", "FAIL")),
    RepairEvent: (("Primary key", "FAIL"), ("Schema", "FAIL")),
    Vehicle: (("Primary key", "FAIL"), ("Schema", "FAIL")),
    VehicleRepairHistory: (("Primary key", "FAIL"), ("Schema", "FAIL")),
    VehicleReport: (
        ("Primary key", "FAIL"),
        ("VIN not null", "FAIL"),
        ("Publication date not null", "WARN"),
    ),
    WarrantyClaim: (
        ("Primary key", "FAIL"),
        ("Schema", "FAIL"),
        ("Country ISO alpha2 must be null or valid", "WARN"),
    ),
}

EXPECTED_EXPECTATION_TYPES = {
    BillingEntry: (
        "_PrimaryKeyExpectation",
        "_SchemaEqualsExpectation",
        "AllExpectation",
        "AllExpectation",
        "AllExpectation",
        "_NonNullExpectation",
        "_NonNullExpectation",
        "_NonNullExpectation",
        "_NonNullExpectation",
        "_NonNullExpectation",
        "_NonNullExpectation",
    ),
    ClaimAttachment: (
        "_PrimaryKeyExpectation",
        "_NonNullExpectation",
        "_NonNullExpectation",
        "_NonNullExpectation",
    ),
    ClaimExtraItem: (
        "_PrimaryKeyExpectation",
        "_SchemaContainsExpectation",
        "_NonNullExpectation",
    ),
    ClaimLaborItem: (
        "_PrimaryKeyExpectation",
        "_SchemaContainsExpectation",
        "_NonNullExpectation",
    ),
    ClaimPartItem: ("_PrimaryKeyExpectation", "_SchemaContainsExpectation"),
    Dtc: ("_PrimaryKeyExpectation", "_SchemaEqualsExpectation"),
    DtcCode: ("_PrimaryKeyExpectation", "_SchemaEqualsExpectation"),
    Invoice: ("_PrimaryKeyExpectation", "_SchemaEqualsExpectation"),
    InvoiceValidationAggregate: ("_PrimaryKeyExpectation",) + ("_ComparisonExpectation",) * 7,
    InvoiceProjectLink: ("_SchemaEqualsExpectation",),
    InvoiceClaimLink: ("_PrimaryKeyExpectation",),
    MasterTable: ("_SchemaEqualsExpectation", "AnyExpectation"),
    Project: ("_PrimaryKeyExpectation", "_SchemaEqualsExpectation"),
    RepairEvent: ("_PrimaryKeyExpectation", "_SchemaContainsExpectation"),
    Vehicle: ("_PrimaryKeyExpectation", "_SchemaEqualsExpectation"),
    VehicleRepairHistory: ("_PrimaryKeyExpectation", "_SchemaEqualsExpectation"),
    VehicleReport: (
        "_PrimaryKeyExpectation",
        "_NonNullExpectation",
        "_NonNullExpectation",
    ),
    WarrantyClaim: (
        "_PrimaryKeyExpectation",
        "_SchemaContainsExpectation",
        "AnyExpectation",
    ),
}

PREFIXED_CHECK_CLASSES = tuple(
    cls for cls in CHECK_CLASSES if cls is not InvoiceValidationAggregate
)

EXPECTED_INVOICE_VALIDATION_COLUMNS = (
    "invoice_pk",
    "repair_event_count",
    "critical_warning_repair_event_count",
    "info_pass_repair_event_count",
    "contestable_cost_critical",
    "repair_events_critical_count",
    "total_critical_flag_count",
    "triggered_critical_rules",
    "contestable_cost_warning",
    "repair_events_warning_count",
    "total_warning_flag_count",
    "triggered_warning_rules",
    "warning_rule_distribution",
    "critical_rule_distribution",
    "total_contestable_cost",
    "contestable_cost_ratio",
    "contestable_cost_ratio_critical",
    "claim_count_critical",
    "claim_count_warning",
    "claim_count_info",
    "claim_count_pass",
    "claim_total_cost_tf_critical",
    "claim_total_cost_tf_warning",
    "claim_total_cost_tf_info",
    "claim_total_cost_tf_pass",
    "claim_contestable_cost_critical",
    "claim_contestable_cost_warning",
    "claim_contestable_cost_info",
    "claim_contestable_cost_pass",
    "claim_contestable_ratio_critical",
    "claim_contestable_ratio_warning",
    "claim_contestable_ratio_total",
)


def _schema_signature(schema):
    return tuple((name, str(dtype)) for name, dtype in schema.items())


def _schema_digest(schema):
    payload = json.dumps(_schema_signature(schema), separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _check_signature(checks):
    return tuple((check.name, check.on_error) for check in checks)


def _expectation_type_signature(checks):
    return tuple(type(check.expectation).__name__ for check in checks)


def test_all_schema_column_order_and_types_match_the_baseline():
    assert set(SCHEMA_CLASSES) == set(EXPECTED_SCHEMA_DIGESTS)
    for name, schema_class in SCHEMA_CLASSES.items():
        actual = _schema_digest(schema_class.SCHEMA)
        assert actual == EXPECTED_SCHEMA_DIGESTS[name], _schema_signature(
            schema_class.SCHEMA
        )


def test_schema_column_aliases_match_schema_names():
    for schema_class in SCHEMA_CLASSES.values():
        for column_name in schema_class.SCHEMA.names():
            assert getattr(schema_class, column_name) == column_name


def test_volvo_schema_extensions_add_voc_code_before_voc():
    assert hasattr(WarrantyClaim, "VOLVO_SCHEMA")
    assert hasattr(MasterTable, "VOLVO_SCHEMA")
    assert WarrantyClaim.voc_code == "voc_code"
    assert MasterTable.voc_code == "voc_code"

    warranty_names = WarrantyClaim.VOLVO_SCHEMA.names()
    master_names = MasterTable.VOLVO_SCHEMA.names()
    assert warranty_names[warranty_names.index("voc") - 1] == "voc_code"
    assert master_names[master_names.index("voc") - 1] == "voc_code"
    assert WarrantyClaim.VOLVO_SCHEMA["voc_code"] == WarrantyClaim.SCHEMA["voc"]
    assert MasterTable.VOLVO_SCHEMA["voc_code"] == MasterTable.SCHEMA["voc"]


def test_schema_variants_preserve_their_existing_subset_contracts():
    optional_source_columns = {"source_invoice_id", "source_file_name"}
    for schema_class in (ClaimExtraItem, ClaimLaborItem, ClaimPartItem):
        expected = [
            name
            for name in schema_class.SCHEMA.names()
            if name not in optional_source_columns
        ]
        assert schema_class.REQUIRED_SCHEMA.names() == expected
        assert [
            schema_class.REQUIRED_SCHEMA[name] for name in expected
        ] == [schema_class.SCHEMA[name] for name in expected]

    assert VehicleReport.ONTOLOGY_SCHEMA.names() == [
        name for name in VehicleReport.SCHEMA.names() if name != "media_item_rid"
    ]
    assert tuple(InvoiceValidationAggregate.COLUMNS) == EXPECTED_INVOICE_VALIDATION_COLUMNS


def test_primary_key_constants_match_the_existing_expectations():
    for schema_class, expected_primary_key in PRIMARY_KEYS.items():
        assert schema_class.PRIMARY_KEY == expected_primary_key


def test_all_check_factories_are_classmethods():
    for schema_class in CHECK_CLASSES:
        assert isinstance(schema_class.__dict__["checks"], classmethod)


def test_check_names_severity_order_and_prefixing_are_preserved():
    for schema_class, expected in EXPECTED_CHECKS.items():
        assert _check_signature(schema_class.checks()) == expected

    for schema_class in PREFIXED_CHECK_CLASSES:
        expected = tuple(
            (f"TEST - {name}", severity)
            for name, severity in EXPECTED_CHECKS[schema_class]
        )
        assert _check_signature(schema_class.checks(prefix="TEST")) == expected

    assert _check_signature(
        InvoiceValidationAggregate.checks(prefix="TEST")
    ) == EXPECTED_CHECKS[InvoiceValidationAggregate]


def test_expectation_types_preserve_primary_key_schema_and_value_semantics():
    for schema_class, expected in EXPECTED_EXPECTATION_TYPES.items():
        assert _expectation_type_signature(schema_class.checks()) == expected


def test_warranty_claim_strict_checks_use_the_explicit_canonical_keyword():
    expected = EXPECTED_CHECKS[WarrantyClaim] + (
        ("Mileage type must be 'kilometer' or 'mile'", "FAIL"),
    )
    checks = WarrantyClaim.checks(enforce_canonical_values=True)
    assert _check_signature(checks) == expected
    assert _expectation_type_signature(checks) == EXPECTED_EXPECTATION_TYPES[
        WarrantyClaim
    ] + ("AllExpectation",)
