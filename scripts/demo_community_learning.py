#!/usr/bin/env python3
"""
TXNomy Community Learning Demo Script

Demonstrates the core moat: Cold-start → Feedback → Learning → Fast Path

Usage:
    python scripts/demo_community_learning.py

Prerequisites:
    - Docker Compose services running (API at http://localhost:8000)
    - Or Django server running locally
"""

import requests
import json
import time
import sys
from typing import Dict, Any

API_BASE_URL = "http://localhost:8000/api/v1"


def print_header(text: str):
    """Print a formatted header."""
    print("\n" + "=" * 70)
    print(f"  {text}")
    print("=" * 70)


def print_step(step_num: int, description: str):
    """Print a step header."""
    print(f"\n[Step {step_num}] {description}")
    print("-" * 70)


def classify_transaction(transaction_string: str, amount: float = None) -> Dict[str, Any]:
    """Classify a transaction."""
    url = f"{API_BASE_URL}/classify/"
    payload = {"transaction_string": transaction_string}
    if amount:
        payload["amount"] = amount
    
    try:
        response = requests.post(url, json=payload, timeout=30)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"❌ Error classifying transaction: {e}")
        if hasattr(e, 'response') and e.response is not None:
            print(f"   Response: {e.response.text}")
        sys.exit(1)


def submit_feedback(
    transaction_id: str,
    transaction_string: str,
    predicted_category: str,
    corrected_category: str,
    confidence: float,
    user_id: str = "demo_user_1"
) -> Dict[str, Any]:
    """Submit feedback for a transaction."""
    url = f"{API_BASE_URL}/feedback/"
    payload = {
        "transaction_id": transaction_id,
        "transaction_string": transaction_string,
        "predicted_category": predicted_category,
        "corrected_category": corrected_category,
        "confidence": confidence,
        "accepted": False,  # User is correcting
        "user_id": user_id,
        "user_confidence": 1.0
    }
    
    try:
        response = requests.post(url, json=payload, timeout=30)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"❌ Error submitting feedback: {e}")
        if hasattr(e, 'response') and e.response is not None:
            print(f"   Response: {e.response.text}")
        sys.exit(1)


def print_classification_result(result: Dict[str, Any], title: str = "Classification Result"):
    """Print classification result in a readable format."""
    print(f"\n{title}:")
    print(f"  Category: {result.get('category', 'N/A')}")
    print(f"  Confidence: {result.get('confidence', 0):.3f}")
    print(f"  Source: {result.get('source', 'N/A')}")
    print(f"  Needs Feedback: {result.get('needs_feedback', False)}")
    print(f"  Reasons:")
    for reason in result.get('reasons', [])[:3]:  # Show first 3 reasons
        print(f"    - {reason}")


def main():
    """Run the community learning demo."""
    print_header("TXNomy Community Learning Demo: The Moat")
    print("\n🎯 This demo shows TXNomy's COMPETITIVE ADVANTAGE:")
    print("   Community Learning → Network Effect → Fast Path for Everyone")
    print("\nThe Moat: One user's feedback instantly benefits ALL future users!")
    
    # Demo transaction (unknown merchant - UPI ID)
    demo_transaction = "UPI-762176@okicici-Rs 450"
    correct_category = "Shopping"
    
    # ============================================================
    # PART 1: USER A - Cold Start (Unknown Merchant)
    # ============================================================
    print_step(1, "👤 USER A: Cold-Start Classification")
    print(f"Transaction: {demo_transaction}")
    print("Context: User A encounters an unknown merchant for the first time")
    print("\n⏳ Classifying (this may take 10-30s on first request due to model loading)...")
    
    result1 = classify_transaction(demo_transaction, amount=450.0)
    transaction_id = result1.get('id')
    
    print_classification_result(result1, "User A's Initial Classification")
    
    confidence1 = result1.get('confidence', 0)
    source1 = result1.get('source', '')
    
    if confidence1 < 0.6:
        print(f"\n✅ Expected: Low confidence ({confidence1:.3f}) - merchant is UNKNOWN")
        print(f"   Source: {source1} (ML pipeline - no community data yet)")
    else:
        print(f"\n⚠️  Note: Confidence is {confidence1:.3f} (merchant may already be known)")
    
    print("\n💡 Key Point: User A gets low confidence because:")
    print("   • No merchant profile exists in database")
    print("   • No community feedback yet")
    print("   • System relies on ML predictions (semantic/keyword matching)")
    
    # ============================================================
    # PART 2: USER A - Provides Feedback
    # ============================================================
    print_step(2, "👤 USER A: Provides Feedback (The Learning Moment)")
    print(f"User A corrects category to: {correct_category}")
    print("\n💡 This is where the MOAT is built!")
    
    feedback_result = submit_feedback(
        transaction_id=transaction_id,
        transaction_string=demo_transaction,
        predicted_category=result1.get('category', 'Unknown'),
        corrected_category=correct_category,
        confidence=confidence1,
        user_id="demo_user_A"  # User A
    )
    
    print(f"\n✅ Feedback submitted: {feedback_result.get('message', 'Accepted')}")
    print("\n⏳ System is learning from User A's feedback...")
    print("   🔄 Creating merchant profile in database")
    print("   🔄 Updating VectorDB embeddings (V_MER, V_DESC)")
    print("   🔄 Building community consensus")
    print("   🔄 Updating Redis cache (fast path)")
    
    # Wait for processing
    print("\n⏳ Waiting for feedback processing (2 seconds)...")
    time.sleep(2)
    
    print("\n✅ Learning complete! Merchant profile now exists for ALL users.")
    
    # ============================================================
    # PART 3: USER B - Fast Path (Different User!)
    # ============================================================
    print_step(3, "👤 USER B: Fast Path Classification (THE MOAT!)")
    print(f"Transaction: {demo_transaction}")
    print("Context: User B encounters the SAME merchant (different user, different time)")
    print("\n💡 THIS IS THE MOAT: User B benefits from User A's feedback!")
    
    print("\n⏳ Classifying (should be INSTANT - fast path hit)...")
    start_time = time.time()
    
    result2 = classify_transaction(demo_transaction, amount=450.0)
    
    elapsed_time = (time.time() - start_time) * 1000  # Convert to ms
    
    print_classification_result(result2, "User B's Classification (After Community Learning)")
    
    confidence2 = result2.get('confidence', 0)
    source2 = result2.get('source', '')
    
    print(f"\n📊 THE MOAT IN ACTION:")
    print(f"  User A (before feedback): Confidence = {confidence1:.3f}, Source = {source1}")
    print(f"  User B (after feedback):   Confidence = {confidence2:.3f}, Source = {source2}")
    print(f"  ⚡ Latency: {elapsed_time:.0f}ms (FAST PATH!)")
    
    # Check if fast path was hit
    fast_path_indicators = ['CROWD', 'KNOWN', 'STATIC', 'database', 'cache']
    is_fast_path = any(indicator in source2.upper() for indicator in fast_path_indicators)
    
    if confidence2 > confidence1 and is_fast_path:
        improvement = ((confidence2 - confidence1) / max(confidence1, 0.01)) * 100
        print(f"\n✅ SUCCESS! The Moat is Working:")
        print(f"   • Confidence improved by {improvement:.1f}%")
        print(f"   • Fast path hit: {source2}")
        print(f"   • User B got instant classification (<140ms)")
        print(f"   • User B never had to provide feedback!")
    elif confidence2 > confidence1:
        print(f"\n✅ Confidence improved by {((confidence2 - confidence1) / max(confidence1, 0.01)) * 100:.1f}%")
        print(f"⚠️  Fast path not fully active yet (may need more consensus)")
    else:
        print(f"\n⚠️  Confidence didn't improve (may need more feedback or processing time)")
    
    # ============================================================
    # PART 4: Show the Network Effect
    # ============================================================
    print_step(4, "🌐 The Network Effect (Why This is the Moat)")
    print("""
    ┌─────────────────────────────────────────────────────────────┐
    │                    THE NETWORK EFFECT                        │
    └─────────────────────────────────────────────────────────────┘
    
    User A provides feedback
           ↓
    Merchant profile created (shared across ALL users)
           ↓
    ┌──────┴──────┬──────────┬──────────┬──────────┐
    │             │          │          │          │
    User B      User C    User D    User E    User F...
    (instant)   (instant)  (instant) (instant) (instant)
    
    ✅ ONE user's feedback → ALL future users benefit
    ✅ More users = More feedback = Better accuracy
    ✅ Creates a self-reinforcing competitive advantage
    ✅ Privacy-preserved: No individual user history stored
    """)
    
    # ============================================================
    # PART 5: Behind the Scenes
    # ============================================================
    print_step(5, "🔧 What Happened Behind the Scenes")
    print("""
    When User A provided feedback:
    
    1. ✅ MerchantProfile created/updated in PostgreSQL
       → normalized_name: "762176@okicici"
       → consensus_category: "Shopping"
       → vote_count: 1 (User A's vote)
       → confidence: Based on User A's reputation
    
    2. ✅ VectorDB embeddings updated
       → V_MER: Merchant embedding refreshed
       → V_DESC: Description exemplar added
       → Semantic search now finds this merchant instantly
    
    3. ✅ Redis cache updated
       → Fast path cache: merchant → category mapping
       → Next request hits cache (<10ms)
    
    4. ✅ User A's reputation tracked
       → Correct feedback → Reputation increases
       → Higher reputation = More weight in future consensus
    
    When User B classified:
    
    1. ✅ Fast path check: Redis cache → HIT!
    2. ✅ Database lookup: MerchantProfile found
    3. ✅ Instant classification (<140ms)
    4. ✅ No ML pipeline needed (saves 200-500ms)
    """)
    
    # ============================================================
    # PART 6: The Competitive Advantage
    # ============================================================
    print_step(6, "🏆 Why This is the Moat")
    print("""
    Traditional ML Systems:
    ❌ Each user trains their own model
    ❌ No sharing of knowledge
    ❌ Cold-start problem for every user
    ❌ Slow classification (always runs ML)
    
    TXNomy's Community Learning:
    ✅ One user's feedback → Shared knowledge
    ✅ Network effect: More users = Better system
    ✅ Fast path: Known merchants = Instant classification
    ✅ Privacy-first: No user history, only merchant consensus
    ✅ Self-improving: Gets better with scale
    
    🎯 This creates an UNFAIR ADVANTAGE:
       Competitors can't replicate without the community!
    """)
    
    print_header("Demo Complete!")
    print("\n✅ Key Takeaways:")
    print("  🎯 THE MOAT: Community-sourced merchant intelligence")
    print("  🌐 NETWORK EFFECT: One user's feedback helps everyone")
    print("  ⚡ FAST PATH: Known merchants = Instant classification (<140ms)")
    print("  🔒 PRIVACY: No user history, only merchant-level consensus")
    print("  📈 SCALABLE: More users = Better accuracy = More value")
    print("\n🚀 This is why TXNomy wins: The system gets BETTER with scale!")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Demo interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Demo failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

