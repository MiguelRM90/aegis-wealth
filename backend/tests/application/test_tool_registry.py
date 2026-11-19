"""Unit tests for the in-process `ToolRegistry` and all 11 domain tools (Subtask 3.1)."""

from __future__ import annotations

from typing import cast

import pytest

from aegis_wealth.adapters.fakes import FakeLLMProviderAdapter
from aegis_wealth.application.ports import ToolCallRequest
from aegis_wealth.application.tool_registry import (
    DuplicateToolError,
    InspectIsinToolInput,
    RegisteredTool,
    ToolArgumentsValidationError,
    ToolDomainExecutionError,
    ToolRegistry,
    UnknownToolError,
    create_default_tool_registry,
)
from aegis_wealth.domain.quantitative_engines import (
    DcaVsDvaResult,
    IsinInspectionResult,
    RebalancingPlan,
    TerComparisonResult,
    TerDragResult,
    inspect_isin,
)
from aegis_wealth.domain.tax_engines import (
    EtfVsFundRebalanceComparison,
    FifoSaleResult,
    FundTransferResult,
    SavingsBaseCompensatedResult,
    SavingsTaxResult,
    TwoMonthDeferralResult,
)

EXPECTED_TOOL_NAMES = (
    "inspect_isin",
    "calculate_ter_drag",
    "compare_ter_drag",
    "simulate_dca_vs_dva",
    "calculate_rebalancing",
    "calculate_savings_tax",
    "process_fifo_sale",
    "evaluate_two_month_rule",
    "execute_fund_transfer",
    "compare_etf_vs_fund_rebalance_tax",
    "compensate_savings_base",
)


def test_default_registry_registers_all_eleven_domain_tools_and_schemas() -> None:
    registry = create_default_tool_registry()

    assert registry.list_tool_names() == EXPECTED_TOOL_NAMES
    specs = registry.list_specifications()
    assert len(specs) == 11

    for spec in specs:
        assert spec == registry.get_specification(spec.name)
        assert spec.description
        schema = spec.parameters_json_schema
        assert schema.get("type") == "object"
        assert schema.get("additionalProperties") is False
        assert isinstance(schema.get("properties"), dict)

    # Verify StrictDecimal fields emit string JSON Schema to prevent LLM float generation
    ter_schema = registry.get_specification("calculate_ter_drag").parameters_json_schema
    assert isinstance(ter_schema.get("properties"), dict)
    properties = cast(dict[str, object], ter_schema["properties"])
    assert isinstance(properties.get("initial_capital_amount"), dict)
    capital_prop = cast(dict[str, object], properties["initial_capital_amount"])
    assert capital_prop.get("type") == "string"


def test_registry_registration_guards_and_unknown_tool_errors() -> None:
    registry = ToolRegistry()
    registry.register(
        name="inspect_isin",
        description="Inspect ISIN.",
        args_model=InspectIsinToolInput,
        handler=lambda args: inspect_isin(args.raw_code),
    )

    with pytest.raises(DuplicateToolError, match="already registered"):
        registry.register(
            name="inspect_isin",
            description="Duplicate.",
            args_model=InspectIsinToolInput,
            handler=lambda args: inspect_isin(args.raw_code),
        )

    with pytest.raises(UnknownToolError, match="not registered"):
        registry.get_specification("non_existent_tool")

    with pytest.raises(UnknownToolError, match="not registered"):
        registry.execute(ToolCallRequest(tool_name="non_existent_tool", arguments={}))

    with pytest.raises(ValueError, match="Tool name cannot be empty"):
        RegisteredTool(
            name="   ",
            description="Valid description",
            args_model=InspectIsinToolInput,
            handler=lambda args: inspect_isin(args.raw_code),
        )

    with pytest.raises(ValueError, match="Tool description cannot be empty"):
        RegisteredTool(
            name="valid_name",
            description="   ",
            args_model=InspectIsinToolInput,
            handler=lambda args: inspect_isin(args.raw_code),
        )


def test_execute_inspect_isin_tool() -> None:
    registry = create_default_tool_registry()

    result = registry.execute(
        ToolCallRequest(
            tool_name="inspect_isin",
            arguments={"raw_code": "ie00bk5bqt80"},
        )
    )

    assert result.tool_name == "inspect_isin"
    assert isinstance(result.output_model, IsinInspectionResult)
    assert result.output_model.is_valid is True
    assert result.serialized_output["normalized_input"] == "IE00BK5BQT80"
    assert result.serialized_output["country_code"] == "IE"
    assert result.serialized_output["expected_check_digit"] == "0"


def test_execute_calculate_and_compare_ter_drag_tools() -> None:
    registry = create_default_tool_registry()

    ter_res = registry.execute(
        ToolCallRequest(
            tool_name="calculate_ter_drag",
            arguments={
                "initial_capital_amount": "10000.00",
                "annual_gross_return_rate": "0.07",
                "annual_ter_rate": "0.0020",
                "years": 20,
            },
        )
    )
    assert isinstance(ter_res.output_model, TerDragResult)
    assert ter_res.serialized_output["gross_terminal_wealth"] == {
        "amount": "38696.84",
        "currency": "EUR",
    }
    assert ter_res.serialized_output["net_terminal_wealth"] == {
        "amount": "37275.64",
        "currency": "EUR",
    }
    assert ter_res.serialized_output["total_fee_drag"] == {
        "amount": "1421.20",
        "currency": "EUR",
    }

    cmp_res = registry.execute(
        ToolCallRequest(
            tool_name="compare_ter_drag",
            arguments={
                "initial_capital_amount": "10000.00",
                "annual_gross_return_rate": "0.07",
                "ter_vehicle_a_rate": "0.0007",
                "ter_vehicle_b_rate": "0.0150",
                "years": 20,
            },
        )
    )
    assert isinstance(cmp_res.output_model, TerComparisonResult)
    assert cmp_res.serialized_output["net_wealth_difference"] == {
        "amount": "9016.10",
        "currency": "EUR",
    }


def test_execute_simulate_dca_vs_dva_and_rebalancing_tools() -> None:
    registry = create_default_tool_registry()

    dca_res = registry.execute(
        ToolCallRequest(
            tool_name="simulate_dca_vs_dva",
            arguments={
                "periodic_amount": "500.00",
                "nav_prices": ["100.00", "80.00", "125.00"],
                "allow_selling": False,
            },
        )
    )
    assert isinstance(dca_res.output_model, DcaVsDvaResult)
    dca_summary = cast(dict[str, object], dca_res.serialized_output["dca"])
    dva_summary = cast(dict[str, object], dca_res.serialized_output["dva"])
    assert dca_summary["total_invested"] == {
        "amount": "1500.00",
        "currency": "EUR",
    }
    assert dva_summary["total_invested"] == {
        "amount": "1100.00",
        "currency": "EUR",
    }

    reb_res = registry.execute(
        ToolCallRequest(
            tool_name="calculate_rebalancing",
            arguments={
                "holdings": [
                    {
                        "isin": "IE00BK5BQT80",
                        "current_value_amount": "7000.00",
                        "target_weight_rate": "0.60",
                    },
                    {
                        "isin": "LU1681048804",
                        "current_value_amount": "3000.00",
                        "target_weight_rate": "0.40",
                    },
                ]
            },
        )
    )
    assert isinstance(reb_res.output_model, RebalancingPlan)
    assert reb_res.serialized_output["total_portfolio_value"] == {
        "amount": "10000.00",
        "currency": "EUR",
    }
    trades = reb_res.serialized_output["trades"]
    assert isinstance(trades, list)
    assert trades[0]["action"] == "SELL"
    assert trades[0]["trade_delta"] == {"amount": "-1000.00", "currency": "EUR"}
    assert trades[1]["action"] == "BUY"
    assert trades[1]["trade_delta"] == {"amount": "1000.00", "currency": "EUR"}


def test_execute_all_six_spanish_irpf_tax_tools() -> None:
    registry = create_default_tool_registry()

    # 1. calculate_savings_tax
    tax_res = registry.execute(
        ToolCallRequest(
            tool_name="calculate_savings_tax",
            arguments={
                "taxable_base_amount": "10000.00",
                "fiscal_year": 2025,
                "apply_withholding": True,
            },
        )
    )
    assert isinstance(tax_res.output_model, SavingsTaxResult)
    # 6000 * 19% (1140) + 4000 * 21% (840) = 1980.00 EUR
    assert tax_res.serialized_output["total_tax"] == {"amount": "1980.00", "currency": "EUR"}
    assert tax_res.serialized_output["withholding_amount"] == {
        "amount": "1900.00",
        "currency": "EUR",
    }

    # 2. process_fifo_sale
    fifo_res = registry.execute(
        ToolCallRequest(
            tool_name="process_fifo_sale",
            arguments={
                "lots": [
                    {
                        "acquisition_date": "2022-01-10",
                        "shares_quantity": "10.000000",
                        "cost_basis_amount": "1000.00",
                    },
                    {
                        "acquisition_date": "2023-06-15",
                        "shares_quantity": "10.000000",
                        "cost_basis_amount": "1500.00",
                    },
                ],
                "shares_to_sell_quantity": "15.000000",
                "sale_unit_price_amount": "200.00",
                "sale_fee_amount": "10.00",
            },
        )
    )
    assert isinstance(fifo_res.output_model, FifoSaleResult)
    # 10 shares @ 1000 + 5 shares @ 750 = 1750 cost basis. Net proceeds = 2990. Gain = 1240.00
    assert fifo_res.serialized_output["allocated_cost_basis"] == {
        "amount": "1750.00",
        "currency": "EUR",
    }
    assert fifo_res.serialized_output["realized_gain_loss"] == {
        "amount": "1240.00",
        "currency": "EUR",
    }

    # 3. evaluate_two_month_rule
    two_month_res = registry.execute(
        ToolCallRequest(
            tool_name="evaluate_two_month_rule",
            arguments={
                "realized_gain_loss_amount": "-1000.00",
                "shares_sold_quantity": "10.000000",
                "sale_date": "2025-05-10",
                "repurchased_lots": [
                    {
                        "acquisition_date": "2025-05-25",
                        "shares_quantity": "4.000000",
                        "cost_basis_amount": "380.00",
                    }
                ],
                "fiscal_year": 2025,
            },
        )
    )
    assert isinstance(two_month_res.output_model, TwoMonthDeferralResult)
    assert two_month_res.serialized_output["deferred_loss"] == {
        "amount": "400.00",
        "currency": "EUR",
    }
    assert two_month_res.serialized_output["deductible_loss"] == {
        "amount": "600.00",
        "currency": "EUR",
    }

    # 4. execute_fund_transfer
    transfer_res = registry.execute(
        ToolCallRequest(
            tool_name="execute_fund_transfer",
            arguments={
                "source_lots": [
                    {
                        "acquisition_date": "2021-03-01",
                        "shares_quantity": "20.000000",
                        "cost_basis_amount": "2000.00",
                    }
                ],
                "source_vehicle_type": "INDEX_FUND",
                "target_vehicle_type": "INDEX_FUND",
                "source_nav_amount": "150.00",
                "target_nav_amount": "100.00",
            },
        )
    )
    assert isinstance(transfer_res.output_model, FundTransferResult)
    assert transfer_res.serialized_output["tax_triggered"] == {
        "amount": "0.00",
        "currency": "EUR",
    }
    assert transfer_res.serialized_output["total_target_shares"] == {"quantity": "30.000000"}

    # 5. compare_etf_vs_fund_rebalance_tax
    etf_vs_fund_res = registry.execute(
        ToolCallRequest(
            tool_name="compare_etf_vs_fund_rebalance_tax",
            arguments={
                "lots": [
                    {
                        "acquisition_date": "2020-01-15",
                        "shares_quantity": "100.000000",
                        "cost_basis_amount": "10000.00",
                    }
                ],
                "source_nav_amount": "160.00",
                "target_nav_amount": "80.00",
                "fiscal_year": 2025,
                "etf_sale_fee_amount": "15.00",
                "etf_purchase_fee_amount": "15.00",
            },
        )
    )
    assert isinstance(etf_vs_fund_res.output_model, EtfVsFundRebalanceComparison)
    assert etf_vs_fund_res.serialized_output["fund_tax_paid"] == {
        "amount": "0.00",
        "currency": "EUR",
    }
    assert etf_vs_fund_res.output_model.capital_preserved_by_fund_transfer.amount > 0

    # 6. compensate_savings_base
    comp_res = registry.execute(
        ToolCallRequest(
            tool_name="compensate_savings_base",
            arguments={
                "rcm_net_balance_amount": "4000.00",
                "gpp_net_balance_amount": "-2500.00",
                "fiscal_year": 2025,
            },
        )
    )
    assert isinstance(comp_res.output_model, SavingsBaseCompensatedResult)
    # 25% of 4000 = 1000 offset; net base = 3000; carry-forward GPP loss = 1500
    assert comp_res.serialized_output["cross_compartment_offset"] == {
        "amount": "1000.00",
        "currency": "EUR",
    }
    assert comp_res.serialized_output["net_taxable_savings_base"] == {
        "amount": "3000.00",
        "currency": "EUR",
    }
    assert comp_res.serialized_output["carried_forward_gpp_loss"] == {
        "amount": "1500.00",
        "currency": "EUR",
    }


def test_strict_validation_rejects_floats_booleans_and_extra_fields() -> None:
    registry = create_default_tool_registry()

    # Reject binary float in StrictDecimal field (ADR-0010)
    with pytest.raises(
        ToolArgumentsValidationError, match="Float and boolean values are forbidden"
    ):
        registry.execute(
            ToolCallRequest(
                tool_name="calculate_ter_drag",
                arguments={
                    "initial_capital_amount": 10000.0,
                    "annual_gross_return_rate": "0.07",
                    "annual_ter_rate": "0.0020",
                    "years": 20,
                },
            )
        )

    # Reject boolean disguised as int in StrictDecimal field
    with pytest.raises(
        ToolArgumentsValidationError, match="Float and boolean values are forbidden"
    ):
        registry.execute(
            ToolCallRequest(
                tool_name="calculate_ter_drag",
                arguments={
                    "initial_capital_amount": True,
                    "annual_gross_return_rate": "0.07",
                    "annual_ter_rate": "0.0020",
                    "years": 20,
                },
            )
        )

    # Reject extra undeclared fields (extra="forbid")
    with pytest.raises(ToolArgumentsValidationError, match="Extra inputs are not permitted"):
        registry.execute(
            ToolCallRequest(
                tool_name="inspect_isin",
                arguments={
                    "raw_code": "IE00BK5BQT80",
                    "unexpected_param": "boom",
                },
            )
        )


def test_domain_execution_errors_wrap_domain_invariant_violations() -> None:
    registry = create_default_tool_registry()

    # ETF rejected by Art. 94 LIRPF fund transfer engine
    with pytest.raises(ToolDomainExecutionError, match="listed ETFs are excluded"):
        registry.execute(
            ToolCallRequest(
                tool_name="execute_fund_transfer",
                arguments={
                    "source_lots": [
                        {
                            "acquisition_date": "2022-01-01",
                            "shares_quantity": "10.000000",
                            "cost_basis_amount": "1000.00",
                        }
                    ],
                    "source_vehicle_type": "ETF",
                    "target_vehicle_type": "INDEX_FUND",
                    "source_nav_amount": "120.00",
                    "target_nav_amount": "100.00",
                },
            )
        )

    # Unsupported fiscal year rejected by TaxYearParameters.for_year
    with pytest.raises(ToolDomainExecutionError, match="Unsupported Spanish IRPF fiscal year"):
        registry.execute(
            ToolCallRequest(
                tool_name="calculate_savings_tax",
                arguments={
                    "taxable_base_amount": "5000.00",
                    "fiscal_year": 2018,
                },
            )
        )


def test_execute_batch_integrates_with_fake_llm_provider_tool_calling() -> None:
    registry = create_default_tool_registry()
    llm = FakeLLMProviderAdapter()

    planned_calls = (
        ToolCallRequest(
            tool_name="inspect_isin",
            arguments={"raw_code": "IE00BK5BQT80"},
        ),
        ToolCallRequest(
            tool_name="calculate_savings_tax",
            arguments={"taxable_base_amount": "6000.00", "fiscal_year": 2025},
        ),
    )
    llm.register_tool_response(planned_calls, text_response=None)

    llm_response = llm.generate_with_tools(
        prompt="Inspect IE00BK5BQT80 and calculate tax on 6000 EUR for 2025.",
        tools=registry.list_specifications(),
    )
    batch_results = registry.execute_batch(llm_response.tool_calls)

    assert len(batch_results) == 2
    assert batch_results[0].tool_name == "inspect_isin"
    assert batch_results[0].serialized_output["is_valid"] is True
    assert batch_results[1].tool_name == "calculate_savings_tax"
    assert batch_results[1].serialized_output["total_tax"] == {
        "amount": "1140.00",
        "currency": "EUR",
    }
