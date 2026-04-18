from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from typing import List
from app.core.models import SanitizationRequest, SanitizationResponse, SanitizationStrategy, BatchSanitizationResponse
from app.services.sanitization.redaction import RedactionSanitizer
from app.services.sanitization.pseudonymization import PseudonymizationSanitizer
from app.services.sanitization.generalization import GeneralizationSanitizer
from app.services.evaluation.privacy import PrivacyEvaluator
from app.services.evaluation.utility import UtilityScorer
from app.services.ingestion import IngestionService

router = APIRouter()

# Initialize services globally for now (simple DI)
redaction_service = RedactionSanitizer()
pseudonym_service = PseudonymizationSanitizer()
generalization_service = GeneralizationSanitizer()
privacy_evaluator = PrivacyEvaluator()
utility_scorer = UtilityScorer()

def get_sanitizer(strategy: SanitizationStrategy):
    if strategy == SanitizationStrategy.REDACTION:
        return redaction_service
    elif strategy == SanitizationStrategy.PSEUDONYMIZATION:
        return pseudonym_service
    elif strategy == SanitizationStrategy.GENERALIZATION:
        return generalization_service
    else:
        raise HTTPException(status_code=400, detail="Invalid strategy")

@router.post("/sanitize", response_model=SanitizationResponse)
async def sanitize_text(request: SanitizationRequest):
    sanitizer = get_sanitizer(request.strategy)
    sanitized_text = sanitizer.sanitize(request.text)
    
    # Evaluate
    # Note: this endpoint was built for the old PII-scrubbing paradigm. The
    # current project's utility is defined over LLM responses (R_raw vs R_san)
    # — see scripts/run_utility_pipeline.py. We reuse u_embed here as a
    # quick text-to-text similarity proxy just so this endpoint stays useful.
    privacy_score = privacy_evaluator.evaluate_privacy(request.text, sanitized_text)
    utility_score = utility_scorer.u_embed(request.text, sanitized_text)
    
    return SanitizationResponse(
        original_text=request.text,
        sanitized_text=sanitized_text,
        strategy=request.strategy,
        privacy_score=privacy_score,
        utility_score=utility_score
    )

@router.post("/sanitize/file")
async def sanitize_file(
    file: UploadFile = File(...), 
    strategy: SanitizationStrategy = SanitizationStrategy.REDACTION
):
    sanitizer = get_sanitizer(strategy)
    results = []
    
    content = await file.read()
    filename = file.filename
    
    async for chunk in IngestionService.process_file(content, filename):
        sanitized_chunk = sanitizer.sanitize_batch(chunk)
        # Compute aggregate metrics or return list? 
        # For simplicity, just return the list of sanitized strings for now.
        # Evaluation on large files might be slow, so skipping per-item eval for bulk upload in this MVP.
        results.extend(sanitized_chunk)
        
    return {"filename": filename, "sanitized_count": len(results), "sample": results[:5]}
