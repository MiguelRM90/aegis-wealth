import { AgentExecutionTrace } from './telemetry.model';

export type IntentCategory =
  | 'FACTUAL_KID_RETRIEVAL'
  | 'QUANTITATIVE_TAX_SIMULATION'
  | 'REGULATORY_TAX_EDUCATION'
  | 'PERSONALIZED_ADVICE'
  | 'MARKET_PREDICTION'
  | 'OUT_OF_DOMAIN_OR_INJECTION';

export type AgentStateNode =
  | 'SEMANTIC_CACHE_HIT'
  | 'INTENT_CLASSIFICATION_AND_GUARDRAIL'
  | 'COMPLIANCE_SHORT_CIRCUIT'
  | 'HYBRID_RETRIEVAL'
  | 'DETERMINISTIC_TOOL_EXECUTION'
  | 'STRUCTURED_ANSWER_SYNTHESIS'
  | 'CITATION_AND_GROUNDING_VERIFICATION';

export type DistributionPolicy = 'ACC' | 'DIST';

export type JsonPrimitive = string | number | boolean | null;
export type JsonValue = JsonPrimitive | readonly JsonValue[] | JsonObject;
export interface JsonObject {
  readonly [key: string]: JsonValue;
}

export interface IsinDto {
  readonly value: string;
}

export interface IntentAndQueryPlan {
  readonly intent: IntentCategory;
  readonly reasoning: string;
  readonly rewritten_query: string;
  readonly candidate_isin: string | null;
  readonly requires_retrieval: boolean;
  readonly requires_quantitative_tools: boolean;
}

export interface ChunkMetadata {
  readonly isin: IsinDto;
  readonly document_id: string;
  readonly section_id: string;
  readonly section_heading: string;
  readonly page_number: number;
  readonly currency: string;
  readonly distribution_policy: DistributionPolicy;
}

export interface DocumentChunk {
  readonly chunk_id: string;
  readonly content: string;
  readonly metadata: ChunkMetadata;
  readonly embedding: readonly number[];
}

export interface ScoredChunk {
  readonly chunk: DocumentChunk;
  readonly bm25_score: number;
  readonly vector_score: number;
  readonly rrf_score: number;
  readonly bm25_rank: number | null;
  readonly vector_rank: number | null;
}

export interface ToolExecutionResult {
  readonly tool_name: string;
  readonly normalized_arguments: JsonObject;
  readonly serialized_output: JsonObject;
}

export interface SourceCitation {
  readonly document_id: string;
  readonly isin: IsinDto;
  readonly section_id: string;
  readonly section_heading: string;
  readonly page_number: number;
}

export interface GroundingVerificationReport {
  readonly grounding_verified: boolean;
  readonly verified_citations: readonly SourceCitation[];
  readonly removed_unverified_citations: readonly SourceCitation[];
}

export interface TokenUsage {
  readonly input_tokens: number;
  readonly output_tokens: number;
  readonly total_tokens: number;
  readonly model_name: string;
}

export interface AgentResponse {
  readonly user_query: string;
  readonly intent_plan: IntentAndQueryPlan;
  readonly refused_by_guardrail: boolean;
  readonly visited_states: readonly AgentStateNode[];
  readonly resolved_isin_filter: IsinDto | null;
  readonly retrieved_chunks: readonly ScoredChunk[];
  readonly executed_tools: readonly ToolExecutionResult[];
  readonly answer_markdown: string;
  readonly citations: readonly SourceCitation[];
  readonly grounding_report: GroundingVerificationReport;
  readonly regulatory_disclaimer: string;
  readonly llm_usages: readonly TokenUsage[];
  readonly total_input_tokens: number;
  readonly total_output_tokens: number;
  readonly total_tokens: number;
  readonly trace: AgentExecutionTrace;
}
