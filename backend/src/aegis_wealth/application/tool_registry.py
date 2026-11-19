"""In-process deterministic ToolRegistry exposing domain quantitative and tax engines.

Implements ADR-0008 (In-process ToolRegistry as single source of truth for both
the agent state machine and the outbound MCP server adapter) and ADR-0010 (exact
Decimal validation and JSON string serialization at boundaries).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import date
from decimal import Decimal
from typing import Annotated

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    ValidationError,
    WithJsonSchema,
)

from aegis_wealth.application.ports import ToolCallRequest, ToolSpecification
from aegis_wealth.domain.quantitative_engines import (
    DcaVsDvaResult,
    IsinInspectionResult,
    PortfolioHolding,
    RebalancingPlan,
    TerComparisonResult,
    TerDragResult,
    calculate_rebalancing,
    calculate_ter_drag,
    compare_ter_drag,
    inspect_isin,
    simulate_dca_vs_dva,
)
from aegis_wealth.domain.tax_engines import (
    EtfVsFundRebalanceComparison,
    FifoSaleResult,
    FundTransferResult,
    SavingsBaseCompensatedResult,
    SavingsTaxResult,
    TaxLot,
    TwoMonthDeferralResult,
    VehicleType,
    calculate_savings_tax,
    compare_etf_vs_fund_rebalance_tax,
    compensate_savings_base,
    evaluate_two_month_rule,
    execute_fund_transfer,
    process_fifo_sale,
)
from aegis_wealth.domain.value_objects import (
    Currency,
    Isin,
    Money,
    Percentage,
    Shares,
    TaxYearParameters,
    parse_strict_decimal,
)

StrictDecimal = Annotated[
    Decimal,
    BeforeValidator(parse_strict_decimal),
    PlainSerializer(lambda value: str(value), return_type=str, when_used="json"),
    WithJsonSchema(
        {
            "type": "string",
            "pattern": r"^-?\d+(\.\d+)?$",
            "description": "Exact base-10 decimal encoded as a string (never a binary float).",
        }
    ),
]


class ToolRegistryError(Exception):
    """Base exception for ToolRegistry registration, validation, and execution failures."""


class DuplicateToolError(ToolRegistryError):
    """Raised when attempting to register a tool name that already exists."""


class UnknownToolError(ToolRegistryError):
    """Raised when looking up or invoking a tool name not present in the registry."""


class ToolArgumentsValidationError(ToolRegistryError):
    """Raised when tool arguments fail Pydantic schema or strict Decimal/VO validation."""


class ToolDomainExecutionError(ToolRegistryError):
    """Raised when a domain engine rejects arguments due to domain invariant violations."""


class ToolExecutionResult(BaseModel):
    """Immutable record of a deterministic in-process tool execution."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tool_name: str
    normalized_arguments: dict[str, object]
    output_model: Annotated[BaseModel | None, Field(default=None, exclude=True)] = None
    serialized_output: dict[str, object]


class RegisteredTool[TArgs: BaseModel, TOut: BaseModel]:
    """Typed binding between a tool name, a Pydantic input schema, and a pure domain handler."""

    def __init__(
        self,
        *,
        name: str,
        description: str,
        args_model: type[TArgs],
        handler: Callable[[TArgs], TOut],
    ) -> None:
        normalized_name = name.strip()
        normalized_description = description.strip()
        if not normalized_name:
            raise ValueError("Tool name cannot be empty.")
        if not normalized_description:
            raise ValueError("Tool description cannot be empty.")

        self._name = normalized_name
        self._description = normalized_description
        self._args_model = args_model
        self._handler = handler
        self._specification = ToolSpecification(
            name=self._name,
            description=self._description,
            parameters_json_schema=self._args_model.model_json_schema(),
        )

    @property
    def name(self) -> str:
        """Return the unique identifier of the registered tool."""
        return self._name

    @property
    def description(self) -> str:
        """Return the human- and LLM-readable description of the tool."""
        return self._description

    @property
    def args_model(self) -> type[TArgs]:
        """Return the Pydantic v2 model class validating input arguments."""
        return self._args_model

    @property
    def specification(self) -> ToolSpecification:
        """Return the immutable `ToolSpecification` with generated JSON Schema."""
        return self._specification

    def execute(self, raw_arguments: Mapping[str, object]) -> ToolExecutionResult:
        """Validate `raw_arguments`, invoke the domain engine, and serialize the output."""
        try:
            validated_args = self._args_model.model_validate(dict(raw_arguments))
        except (ValidationError, ValueError) as exc:
            raise ToolArgumentsValidationError(
                f"Invalid arguments for tool {self._name!r}: {exc}"
            ) from exc

        try:
            domain_result = self._handler(validated_args)
        except ValueError as exc:
            raise ToolDomainExecutionError(
                f"Domain execution failed for tool {self._name!r}: {exc}"
            ) from exc

        return ToolExecutionResult(
            tool_name=self._name,
            normalized_arguments=validated_args.model_dump(mode="json"),
            output_model=domain_result,
            serialized_output=domain_result.model_dump(mode="json"),
        )


class ToolRegistry:
    """In-process registry and dispatcher for deterministic financial and tax tools."""

    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool[BaseModel, BaseModel]] = {}

    def register[TArgs: BaseModel, TOut: BaseModel](
        self,
        *,
        name: str,
        description: str,
        args_model: type[TArgs],
        handler: Callable[[TArgs], TOut],
    ) -> None:
        """Register a typed tool backed by a Pydantic input model and pure handler."""
        normalized_name = name.strip()
        if normalized_name in self._tools:
            raise DuplicateToolError(f"Tool {normalized_name!r} is already registered.")

        tool = RegisteredTool(
            name=normalized_name,
            description=description,
            args_model=args_model,
            handler=handler,
        )
        # Safe covariance erasure inside the internal dictionary; type safety is enforced at entry.
        self._tools[normalized_name] = tool  # type: ignore[assignment]

    def list_tool_names(self) -> tuple[str, ...]:
        """Return all registered tool names in registration order."""
        return tuple(self._tools.keys())

    def get_specification(self, name: str) -> ToolSpecification:
        """Return the `ToolSpecification` for `name`, or raise `UnknownToolError`."""
        tool = self._tools.get(name)
        if tool is None:
            raise UnknownToolError(f"Tool {name!r} is not registered.")
        return tool.specification

    def list_specifications(self) -> tuple[ToolSpecification, ...]:
        """Return all registered `ToolSpecification` entries in registration order."""
        return tuple(tool.specification for tool in self._tools.values())

    def execute(self, call: ToolCallRequest) -> ToolExecutionResult:
        """Dispatch a single `ToolCallRequest` to its registered deterministic handler."""
        tool = self._tools.get(call.tool_name)
        if tool is None:
            raise UnknownToolError(f"Tool {call.tool_name!r} is not registered.")
        return tool.execute(call.arguments)

    def execute_batch(
        self,
        calls: Sequence[ToolCallRequest],
    ) -> tuple[ToolExecutionResult, ...]:
        """Execute a sequence of `ToolCallRequest` items deterministically in order."""
        return tuple(self.execute(call) for call in calls)


# ============================================================================
# Tool Input Contracts (Boundary DTOs)
# ============================================================================


class InspectIsinToolInput(BaseModel):
    """Input schema for the `inspect_isin` tool."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    raw_code: str = Field(
        description="Candidate 12-character ISO 6166 ISIN code to inspect via Luhn mod-10."
    )


class CalculateTerDragToolInput(BaseModel):
    """Input schema for the `calculate_ter_drag` tool."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    initial_capital_amount: StrictDecimal = Field(
        description="Initial lump-sum capital as an exact decimal string (e.g. '10000.00')."
    )
    annual_gross_return_rate: StrictDecimal = Field(
        description="Expected annual gross return as a decimal rate string (e.g. '0.07' for 7%)."
    )
    annual_ter_rate: StrictDecimal = Field(
        description="Annual Total Expense Ratio as a decimal rate string (e.g. '0.0020' for 0.20%)."
    )
    years: int = Field(description="Investment horizon in positive whole years (e.g. 20).")
    currency: Currency = Field(
        default=Currency.EUR,
        description="ISO 4217 currency code (defaults to 'EUR').",
    )


class CompareTerDragToolInput(BaseModel):
    """Input schema for the `compare_ter_drag` tool."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    initial_capital_amount: StrictDecimal = Field(
        description="Initial lump-sum capital as an exact decimal string (e.g. '10000.00')."
    )
    annual_gross_return_rate: StrictDecimal = Field(
        description="Expected annual gross return as a decimal rate string (e.g. '0.07' for 7%)."
    )
    ter_vehicle_a_rate: StrictDecimal = Field(
        description="Annual TER of Vehicle A as a decimal rate string (e.g. '0.0007' for 0.07%)."
    )
    ter_vehicle_b_rate: StrictDecimal = Field(
        description="Annual TER of Vehicle B as a decimal rate string (e.g. '0.0150' for 1.50%)."
    )
    years: int = Field(description="Investment horizon in positive whole years (e.g. 20).")
    currency: Currency = Field(
        default=Currency.EUR,
        description="ISO 4217 currency code (defaults to 'EUR').",
    )


class SimulateDcaVsDvaToolInput(BaseModel):
    """Input schema for the `simulate_dca_vs_dva` tool."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    periodic_amount: StrictDecimal = Field(
        description="Fixed periodic contribution amount as an exact decimal string (e.g. '500.00')."
    )
    nav_prices: tuple[StrictDecimal, ...] = Field(
        description="Chronological sequence of NAV prices per period as decimal strings."
    )
    allow_selling: bool = Field(
        default=False,
        description=(
            "Whether DVA sells shares when portfolio value exceeds target path (default False)."
        ),
    )
    currency: Currency = Field(
        default=Currency.EUR,
        description="ISO 4217 currency code (defaults to 'EUR').",
    )


class PortfolioHoldingToolInput(BaseModel):
    """Single portfolio holding entry for `calculate_rebalancing`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    isin: str = Field(description="Valid 12-character ISO 6166 ISIN of the holding.")
    current_value_amount: StrictDecimal = Field(
        description="Current market valuation of the holding as a decimal string (e.g. '6500.00')."
    )
    target_weight_rate: StrictDecimal = Field(
        description=(
            "Target portfolio weight as a decimal rate string in [0, 1] (e.g. '0.60' for 60%)."
        )
    )


class CalculateRebalancingToolInput(BaseModel):
    """Input schema for the `calculate_rebalancing` tool."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    holdings: tuple[PortfolioHoldingToolInput, ...] = Field(
        description="List of portfolio holdings whose target_weight_rate values sum to '1.0'."
    )
    currency: Currency = Field(
        default=Currency.EUR,
        description="ISO 4217 currency code shared by all holdings (defaults to 'EUR').",
    )


class CalculateSavingsTaxToolInput(BaseModel):
    """Input schema for the `calculate_savings_tax` Spanish IRPF tool."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    taxable_base_amount: StrictDecimal = Field(
        description=(
            "Net positive savings taxable base (Base Liquidable del Ahorro) as a decimal string."
        )
    )
    fiscal_year: int = Field(
        default=2025,
        description=(
            "Spanish IRPF fiscal year (2024, 2025, or 2026) used to load official BOE brackets."
        ),
    )
    apply_withholding: bool = Field(
        default=False,
        description="Whether to compute the 19% Spanish withholding tax on the taxable base.",
    )
    currency: Currency = Field(
        default=Currency.EUR,
        description="ISO 4217 currency code (must be 'EUR' for Spanish IRPF).",
    )


class TaxLotToolInput(BaseModel):
    """FIFO acquisition lot representation for Spanish IRPF tax tools."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    acquisition_date: date = Field(description="ISO 8601 acquisition date of the lot (YYYY-MM-DD).")
    shares_quantity: StrictDecimal = Field(
        description="Positive number of shares in the lot as an exact decimal string."
    )
    cost_basis_amount: StrictDecimal = Field(
        description="Total acquisition cost basis (including purchase fees) as a decimal string."
    )


class ProcessFifoSaleToolInput(BaseModel):
    """Input schema for the `process_fifo_sale` Spanish IRPF tool."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    lots: tuple[TaxLotToolInput, ...] = Field(
        description="Existing homogeneous acquisition lots ordered or unordered by date."
    )
    shares_to_sell_quantity: StrictDecimal = Field(
        description="Number of shares to transmit in FIFO order as a decimal string."
    )
    sale_unit_price_amount: StrictDecimal = Field(
        description="Unit execution price at sale as a decimal string."
    )
    sale_fee_amount: StrictDecimal = Field(
        default=Decimal("0.00"),
        description="Ancillary brokerage fee paid on the sale (Art. 35 LIRPF) as a decimal string.",
    )
    currency: Currency = Field(
        default=Currency.EUR,
        description="ISO 4217 currency code (defaults to 'EUR').",
    )


class EvaluateTwoMonthRuleToolInput(BaseModel):
    """Input schema for the `evaluate_two_month_rule` Spanish IRPF tool (Art. 33.5.f LIRPF)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    realized_gain_loss_amount: StrictDecimal = Field(
        description=(
            "Realized capital gain or loss from the sale (negative for loss, e.g. '-1200.00')."
        )
    )
    shares_sold_quantity: StrictDecimal = Field(
        description="Quantity of shares sold in the loss-making transmission."
    )
    sale_date: date = Field(description="ISO 8601 execution date of the sale (YYYY-MM-DD).")
    repurchased_lots: tuple[TaxLotToolInput, ...] = Field(
        default=(),
        description="Homogeneous repurchase lots acquired around the sale date.",
    )
    fiscal_year: int = Field(
        default=2025,
        description="Spanish IRPF fiscal year (2024, 2025, or 2026).",
    )
    currency: Currency = Field(
        default=Currency.EUR,
        description="ISO 4217 currency code (defaults to 'EUR').",
    )


class ExecuteFundTransferToolInput(BaseModel):
    """Input schema for the `execute_fund_transfer` Spanish IRPF tool (Art. 94.1.a LIRPF)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_lots: tuple[TaxLotToolInput, ...] = Field(
        description="Acquisition lots held in the origin collective investment vehicle."
    )
    source_vehicle_type: VehicleType = Field(
        description="Origin vehicle classification ('INDEX_FUND' or 'ETF')."
    )
    target_vehicle_type: VehicleType = Field(
        description="Target vehicle classification ('INDEX_FUND' or 'ETF')."
    )
    source_nav_amount: StrictDecimal = Field(
        description="Redemption NAV per share of the source vehicle as a decimal string."
    )
    target_nav_amount: StrictDecimal = Field(
        description="Subscription NAV per share of the target vehicle as a decimal string."
    )
    currency: Currency = Field(
        default=Currency.EUR,
        description="ISO 4217 currency code (defaults to 'EUR').",
    )


class CompareEtfVsFundRebalanceTaxToolInput(BaseModel):
    """Input schema for the `compare_etf_vs_fund_rebalance_tax` tool."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    lots: tuple[TaxLotToolInput, ...] = Field(
        description="FIFO acquisition lots of the position being rotated."
    )
    source_nav_amount: StrictDecimal = Field(
        description="Current market price / NAV per share of the origin vehicle."
    )
    target_nav_amount: StrictDecimal = Field(
        description="Current market price / NAV per share of the destination vehicle."
    )
    fiscal_year: int = Field(
        default=2025,
        description="Spanish IRPF fiscal year (2024, 2025, or 2026).",
    )
    etf_sale_fee_amount: StrictDecimal = Field(
        default=Decimal("0.00"),
        description="Brokerage fee for selling the ETF position as a decimal string.",
    )
    etf_purchase_fee_amount: StrictDecimal = Field(
        default=Decimal("0.00"),
        description="Brokerage fee for buying the replacement ETF position as a decimal string.",
    )
    currency: Currency = Field(
        default=Currency.EUR,
        description="ISO 4217 currency code (defaults to 'EUR').",
    )


class CompensateSavingsBaseToolInput(BaseModel):
    """Input schema for the `compensate_savings_base` Spanish IRPF tool (Art. 49 LIRPF)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rcm_net_balance_amount: StrictDecimal = Field(
        description=(
            "Net balance of Capital Mobility Income (RCM: dividends, interest) as a decimal string."
        )
    )
    gpp_net_balance_amount: StrictDecimal = Field(
        description=(
            "Net balance of Capital Gains and Losses (GPP: fund/ETF sales) as a decimal string."
        )
    )
    fiscal_year: int = Field(
        default=2025,
        description="Spanish IRPF fiscal year (2024, 2025, or 2026).",
    )
    currency: Currency = Field(
        default=Currency.EUR,
        description="ISO 4217 currency code (defaults to 'EUR').",
    )


# ============================================================================
# Pure Domain Handlers & Default Registry Factory
# ============================================================================


def _to_domain_tax_lots(
    lots: Sequence[TaxLotToolInput],
    currency: Currency,
) -> tuple[TaxLot, ...]:
    return tuple(
        TaxLot(
            acquisition_date=item.acquisition_date,
            shares=Shares(quantity=item.shares_quantity),
            cost_basis=Money(amount=item.cost_basis_amount, currency=currency),
        )
        for item in lots
    )


def _handle_inspect_isin(args: InspectIsinToolInput) -> IsinInspectionResult:
    return inspect_isin(args.raw_code)


def _handle_calculate_ter_drag(args: CalculateTerDragToolInput) -> TerDragResult:
    return calculate_ter_drag(
        initial_capital=Money(amount=args.initial_capital_amount, currency=args.currency),
        annual_gross_return=Percentage(rate=args.annual_gross_return_rate),
        annual_ter=Percentage(rate=args.annual_ter_rate),
        years=args.years,
    )


def _handle_compare_ter_drag(args: CompareTerDragToolInput) -> TerComparisonResult:
    return compare_ter_drag(
        initial_capital=Money(amount=args.initial_capital_amount, currency=args.currency),
        annual_gross_return=Percentage(rate=args.annual_gross_return_rate),
        ter_vehicle_a=Percentage(rate=args.ter_vehicle_a_rate),
        ter_vehicle_b=Percentage(rate=args.ter_vehicle_b_rate),
        years=args.years,
    )


def _handle_simulate_dca_vs_dva(args: SimulateDcaVsDvaToolInput) -> DcaVsDvaResult:
    return simulate_dca_vs_dva(
        periodic_amount=Money(amount=args.periodic_amount, currency=args.currency),
        nav_series=tuple(Money(amount=price, currency=args.currency) for price in args.nav_prices),
        allow_selling=args.allow_selling,
    )


def _handle_calculate_rebalancing(args: CalculateRebalancingToolInput) -> RebalancingPlan:
    holdings = tuple(
        PortfolioHolding(
            isin=Isin(value=item.isin),
            current_value=Money(amount=item.current_value_amount, currency=args.currency),
            target_weight=Percentage(rate=item.target_weight_rate),
        )
        for item in args.holdings
    )
    return calculate_rebalancing(holdings)


def _handle_calculate_savings_tax(args: CalculateSavingsTaxToolInput) -> SavingsTaxResult:
    params = TaxYearParameters.for_year(args.fiscal_year)
    return calculate_savings_tax(
        taxable_base=Money(amount=args.taxable_base_amount, currency=args.currency),
        params=params,
        apply_withholding=args.apply_withholding,
    )


def _handle_process_fifo_sale(args: ProcessFifoSaleToolInput) -> FifoSaleResult:
    return process_fifo_sale(
        lots=_to_domain_tax_lots(args.lots, args.currency),
        shares_to_sell=Shares(quantity=args.shares_to_sell_quantity),
        sale_unit_price=Money(amount=args.sale_unit_price_amount, currency=args.currency),
        sale_fee=Money(amount=args.sale_fee_amount, currency=args.currency),
    )


def _handle_evaluate_two_month_rule(
    args: EvaluateTwoMonthRuleToolInput,
) -> TwoMonthDeferralResult:
    params = TaxYearParameters.for_year(args.fiscal_year)
    return evaluate_two_month_rule(
        realized_gain_loss=Money(amount=args.realized_gain_loss_amount, currency=args.currency),
        shares_sold=Shares(quantity=args.shares_sold_quantity),
        sale_date=args.sale_date,
        repurchased_lots=_to_domain_tax_lots(args.repurchased_lots, args.currency),
        params=params,
    )


def _handle_execute_fund_transfer(args: ExecuteFundTransferToolInput) -> FundTransferResult:
    return execute_fund_transfer(
        source_lots=_to_domain_tax_lots(args.source_lots, args.currency),
        source_vehicle_type=args.source_vehicle_type,
        target_vehicle_type=args.target_vehicle_type,
        source_nav=Money(amount=args.source_nav_amount, currency=args.currency),
        target_nav=Money(amount=args.target_nav_amount, currency=args.currency),
    )


def _handle_compare_etf_vs_fund_rebalance_tax(
    args: CompareEtfVsFundRebalanceTaxToolInput,
) -> EtfVsFundRebalanceComparison:
    params = TaxYearParameters.for_year(args.fiscal_year)
    return compare_etf_vs_fund_rebalance_tax(
        lots=_to_domain_tax_lots(args.lots, args.currency),
        source_nav=Money(amount=args.source_nav_amount, currency=args.currency),
        target_nav=Money(amount=args.target_nav_amount, currency=args.currency),
        params=params,
        etf_sale_fee=Money(amount=args.etf_sale_fee_amount, currency=args.currency),
        etf_purchase_fee=Money(amount=args.etf_purchase_fee_amount, currency=args.currency),
    )


def _handle_compensate_savings_base(
    args: CompensateSavingsBaseToolInput,
) -> SavingsBaseCompensatedResult:
    params = TaxYearParameters.for_year(args.fiscal_year)
    return compensate_savings_base(
        rcm_net_balance=Money(amount=args.rcm_net_balance_amount, currency=args.currency),
        gpp_net_balance=Money(amount=args.gpp_net_balance_amount, currency=args.currency),
        params=params,
    )


def create_default_tool_registry() -> ToolRegistry:
    """Create the canonical `ToolRegistry` populated with all 11 domain financial and tax tools."""
    registry = ToolRegistry()

    registry.register(
        name="inspect_isin",
        description=(
            "Validate and inspect a 12-character ISO 6166 ISIN code using the Luhn mod-10 "
            "check digit algorithm, returning country code, NSIN, and checksum diagnostics."
        ),
        args_model=InspectIsinToolInput,
        handler=_handle_inspect_isin,
    )
    registry.register(
        name="calculate_ter_drag",
        description=(
            "Compute compounded Total Expense Ratio (TER) fee erosion, gross terminal wealth, "
            "and net terminal wealth over an investment horizon in years."
        ),
        args_model=CalculateTerDragToolInput,
        handler=_handle_calculate_ter_drag,
    )
    registry.register(
        name="compare_ter_drag",
        description=(
            "Compare compounded TER fee erosion side-by-side between two investment vehicles "
            "(Vehicle A vs. Vehicle B) over the same capital, gross return, and horizon."
        ),
        args_model=CompareTerDragToolInput,
        handler=_handle_compare_ter_drag,
    )
    registry.register(
        name="simulate_dca_vs_dva",
        description=(
            "Simulate Dollar-Cost Averaging (DCA) vs. Dollar-Value Averaging (DVA) across a "
            "chronological sequence of Net Asset Value (NAV) observations."
        ),
        args_model=SimulateDcaVsDvaToolInput,
        handler=_handle_simulate_dca_vs_dva,
    )
    registry.register(
        name="calculate_rebalancing",
        description=(
            "Compute exact buy/sell monetary deltas to rebalance a multi-asset portfolio back "
            "to target allocation weights while preserving exact capital conservation."
        ),
        args_model=CalculateRebalancingToolInput,
        handler=_handle_calculate_rebalancing,
    )
    registry.register(
        name="calculate_savings_tax",
        description=(
            "Compute progressive Spanish IRPF savings base tax (Art. 66, 76, and 101 LIRPF) "
            "across versioned fiscal year brackets (2024, 2025, or 2026)."
        ),
        args_model=CalculateSavingsTaxToolInput,
        handler=_handle_calculate_savings_tax,
    )
    registry.register(
        name="process_fifo_sale",
        description=(
            "Execute a partial or full sale of homogeneous securities in chronological FIFO "
            "order (Art. 35 and 37.2 LIRPF) and compute realized capital gain or loss."
        ),
        args_model=ProcessFifoSaleToolInput,
        handler=_handle_process_fifo_sale,
    )
    registry.register(
        name="evaluate_two_month_rule",
        description=(
            "Evaluate the Spanish IRPF two-month (+/- 60 calendar days) anti-wash-sale rule "
            "(Art. 33.5.f LIRPF) for proportional capital loss deferral on homogeneous repurchases."
        ),
        args_model=EvaluateTwoMonthRuleToolInput,
        handler=_handle_evaluate_two_month_rule,
    )
    registry.register(
        name="execute_fund_transfer",
        description=(
            "Execute a tax-deferred transfer (traspaso con subrogación de lotes, Art. 94.1.a "
            "LIRPF) between two eligible UCITS index funds; rejects listed ETFs."
        ),
        args_model=ExecuteFundTransferToolInput,
        handler=_handle_execute_fund_transfer,
    )
    registry.register(
        name="compare_etf_vs_fund_rebalance_tax",
        description=(
            "Compare the net reinvested capital, tax toll, and brokerage drag of rotating an "
            "ETF position (taxable FIFO sale) vs. transferring a UCITS index fund (Art. 94 LIRPF)."
        ),
        args_model=CompareEtfVsFundRebalanceTaxToolInput,
        handler=_handle_compare_etf_vs_fund_rebalance_tax,
    )
    registry.register(
        name="compensate_savings_base",
        description=(
            "Net Spanish IRPF Capital Mobility Income (RCM) and Capital Gains/Losses (GPP) "
            "applying the 25% cross-compartment offset limit and 4-year carry-forward "
            "(Art. 49 LIRPF)."
        ),
        args_model=CompensateSavingsBaseToolInput,
        handler=_handle_compensate_savings_base,
    )

    return registry
