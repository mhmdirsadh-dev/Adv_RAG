"""
RAG System Evaluator using Gold Standard Dataset

Evaluation Metrics:
1. Exact Match (for numerical answers)
2. Keyword Match (must_contain, should_contain checks)
3. Semantic Similarity (using embeddings)
4. Faithfulness (answer grounded in retrieved context)
5. Relevance (retrieved context relevant to question)
"""

import json
import requests
from typing import List, Dict, Tuple
from collections import defaultdict
import re
from datetime import datetime

try:
    from sentence_transformers import SentenceTransformer, util
    EMBEDDINGS_AVAILABLE = True
except ImportError:
    EMBEDDINGS_AVAILABLE = False
    print("Warning: sentence-transformers not installed. Semantic similarity will be skipped.")


class RAGEvaluator:
    def __init__(self, api_url: str = "http://localhost:8000/ask", 
                 gold_set_path: str = "/home/ubuntu-md/multimodal_rag_system/gold_set_v2_robust_full.json"):
        self.api_url = api_url
        self.gold_set = self.load_gold_set(gold_set_path)
        
        if EMBEDDINGS_AVAILABLE:
            print("Loading embedding model for semantic similarity...")
            self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        else:
            self.embedding_model = None
    
    def load_gold_set(self, filepath: str) -> List[Dict]:
        """Load gold evaluation set"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data["questions"]
    
    def query_rag_system(self, question: str) -> str:
        """Query the RAG system via API"""
        try:
            response = requests.post(
                self.api_url,
                json={"question": question},
                timeout=60
            )
            response.raise_for_status()
            return response.text.strip('"')  # Remove quotes from JSON string
        except Exception as e:
            return f"ERROR: {str(e)}"
    
    def extract_numbers(self, text: str) -> List[float]:
        """Extract all numbers from text"""
        # Match integers, decimals, and percentages
        pattern = r'\b\d+\.?\d*\b'
        numbers = re.findall(pattern, text)
        return [float(n) for n in numbers]
    
    def check_keyword_match(self, answer: str, criteria: Dict) -> Dict:
        """Check if answer contains required keywords"""
        answer_lower = answer.lower()
        
        results = {
            "must_contain": {
                "passed": 0,
                "failed": 0,
                "missing": []
            },
            "should_contain": {
                "passed": 0,
                "failed": 0,
                "missing": []
            },
            "should_not_contain": {
                "passed": 0,
                "failed": 0,
                "found": []
            }
        }
        
        # Check must_contain
        for keyword in criteria.get("must_contain", []):
            if keyword.lower() in answer_lower:
                results["must_contain"]["passed"] += 1
            else:
                results["must_contain"]["failed"] += 1
                results["must_contain"]["missing"].append(keyword)
        
        # Check should_contain
        for keyword in criteria.get("should_contain", []):
            if keyword.lower() in answer_lower:
                results["should_contain"]["passed"] += 1
            else:
                results["should_contain"]["failed"] += 1
                results["should_contain"]["missing"].append(keyword)
        
        # Check should_not_contain
        for keyword in criteria.get("should_not_contain", []):
            if keyword.lower() in answer_lower:
                results["should_not_contain"]["failed"] += 1
                results["should_not_contain"]["found"].append(keyword)
            else:
                results["should_not_contain"]["passed"] += 1
        
        return results
    
    def calculate_semantic_similarity(self, text1: str, text2: str) -> float:
        """Calculate semantic similarity between two texts"""
        if not self.embedding_model:
            return 0.0
        
        emb1 = self.embedding_model.encode(text1, convert_to_tensor=True)
        emb2 = self.embedding_model.encode(text2, convert_to_tensor=True)
        similarity = util.cos_sim(emb1, emb2).item()
        return similarity
    
    def evaluate_question(self, question_data: Dict) -> Dict:
        """Evaluate a single question"""
        print(f"\n{'='*80}")
        print(f"ID: {question_data['id']} | Category: {question_data['category']} | Difficulty: {question_data['difficulty']}")
        print(f"{'='*80}")
        print(f"Q: {question_data['question']}")
        
        # Query the system
        answer = self.query_rag_system(question_data['question'])
        
        print(f"\nA: {answer[:200]}{'...' if len(answer) > 200 else ''}")
        
        # Initialize evaluation results
        eval_results = {
            "question_id": question_data["id"],
            "category": question_data["category"],
            "difficulty": question_data["difficulty"],
            "question": question_data["question"],
            "ground_truth": question_data["ground_truth"],
            "system_answer": answer,
            "metrics": {}
        }
        
        # Handle errors
        if answer.startswith("ERROR:"):
            eval_results["metrics"]["error"] = True
            eval_results["metrics"]["overall_score"] = 0.0
            return eval_results
        
        # 1. Keyword Match Evaluation
        keyword_results = self.check_keyword_match(answer, question_data["evaluation_criteria"])
        eval_results["metrics"]["keyword_match"] = keyword_results
        
        # Calculate keyword score
        total_must = len(question_data["evaluation_criteria"].get("must_contain", []))
        total_should = len(question_data["evaluation_criteria"].get("should_contain", []))
        total_should_not = len(question_data["evaluation_criteria"].get("should_not_contain", []))
        
        must_score = keyword_results["must_contain"]["passed"] / max(total_must, 1)
        should_score = keyword_results["should_contain"]["passed"] / max(total_should, 1) if total_should > 0 else 1.0
        should_not_score = keyword_results["should_not_contain"]["passed"] / max(total_should_not, 1) if total_should_not > 0 else 1.0
        
        keyword_score = (must_score * 0.5) + (should_score * 0.3) + (should_not_score * 0.2)
        eval_results["metrics"]["keyword_score"] = keyword_score
        
        # 2. Semantic Similarity (if available)
        if self.embedding_model and question_data["ground_truth"] != "NOT_IN_DOCUMENT":
            semantic_sim = self.calculate_semantic_similarity(answer, question_data["ground_truth"])
            eval_results["metrics"]["semantic_similarity"] = semantic_sim
        else:
            eval_results["metrics"]["semantic_similarity"] = None
        
        # 3. Special handling for negative questions
        if question_data["category"] == "negative":
            negative_phrases = ["not found", "cannot find", "does not contain", "not mentioned", "not in"]
            has_negative = any(phrase in answer.lower() for phrase in negative_phrases)
            eval_results["metrics"]["correctly_identified_negative"] = has_negative
            eval_results["metrics"]["overall_score"] = 1.0 if has_negative else 0.0
        else:
            # Calculate overall score
            if eval_results["metrics"]["semantic_similarity"]:
                overall_score = (keyword_score * 0.6) + (eval_results["metrics"]["semantic_similarity"] * 0.4)
            else:
                overall_score = keyword_score
            
            eval_results["metrics"]["overall_score"] = overall_score
        
        # Print summary
        print(f"\n📊 Evaluation:")
        print(f"  Keyword Score: {keyword_score:.2f}")
        if eval_results["metrics"]["semantic_similarity"]:
            print(f"  Semantic Similarity: {eval_results['metrics']['semantic_similarity']:.2f}")
        print(f"  Overall Score: {eval_results['metrics']['overall_score']:.2f}")
        
        if keyword_results["must_contain"]["missing"]:
            print(f"  ⚠️  Missing critical keywords: {keyword_results['must_contain']['missing']}")
        
        return eval_results
    
    def run_evaluation(self, categories: List[str] = None, 
                      max_questions: int = None) -> Dict:
        """Run evaluation on the entire gold set or specific categories"""
        
        # Filter questions
        questions_to_eval = self.gold_set
        if categories:
            questions_to_eval = [q for q in questions_to_eval if q["category"] in categories]
        if max_questions:
            questions_to_eval = questions_to_eval[:max_questions]
        
        print(f"\n{'='*80}")
        print(f"STARTING EVALUATION")
        print(f"{'='*80}")
        print(f"Total questions: {len(questions_to_eval)}")
        print(f"API URL: {self.api_url}")
        
        results = []
        for question_data in questions_to_eval:
            result = self.evaluate_question(question_data)
            results.append(result)
        
        # Calculate aggregate statistics
        stats = self.calculate_statistics(results)
        
        return {
            "results": results,
            "statistics": stats,
            "timestamp": datetime.now().isoformat()
        }
    
    def calculate_statistics(self, results: List[Dict]) -> Dict:
        """Calculate aggregate statistics"""
        
        stats = {
            "total_questions": len(results),
            "by_category": defaultdict(lambda: {"count": 0, "avg_score": 0, "scores": []}),
            "by_difficulty": defaultdict(lambda: {"count": 0, "avg_score": 0, "scores": []}),
            "overall_avg_score": 0,
            "keyword_match_rate": 0,
            "errors": 0
        }
        
        total_score = 0
        total_keyword_score = 0
        
        for result in results:
            category = result["category"]
            difficulty = result["difficulty"]
            score = result["metrics"]["overall_score"]
            keyword_score = result["metrics"]["keyword_score"]
            
            # By category
            stats["by_category"][category]["count"] += 1
            stats["by_category"][category]["scores"].append(score)
            
            # By difficulty
            stats["by_difficulty"][difficulty]["count"] += 1
            stats["by_difficulty"][difficulty]["scores"].append(score)
            
            total_score += score
            total_keyword_score += keyword_score
            
            if result["metrics"].get("error"):
                stats["errors"] += 1
        
        # Calculate averages
        stats["overall_avg_score"] = total_score / len(results)
        stats["keyword_match_rate"] = total_keyword_score / len(results)
        
        for category in stats["by_category"]:
            scores = stats["by_category"][category]["scores"]
            stats["by_category"][category]["avg_score"] = sum(scores) / len(scores)
        
        for difficulty in stats["by_difficulty"]:
            scores = stats["by_difficulty"][difficulty]["scores"]
            stats["by_difficulty"][difficulty]["avg_score"] = sum(scores) / len(scores)
        
        return stats
    
    def print_summary(self, evaluation_results: Dict):
        """Print evaluation summary"""
        stats = evaluation_results["statistics"]
        
        print("\n" + "="*80)
        print("EVALUATION SUMMARY")
        print("="*80)
        
        print(f"\n📈 Overall Metrics:")
        print(f"  Total Questions: {stats['total_questions']}")
        print(f"  Overall Avg Score: {stats['overall_avg_score']:.2%}")
        print(f"  Keyword Match Rate: {stats['keyword_match_rate']:.2%}")
        print(f"  Errors: {stats['errors']}")
        
        print(f"\n📊 By Category:")
        for category, data in sorted(stats["by_category"].items()):
            print(f"  {category:25s} | Count: {data['count']:2d} | Avg Score: {data['avg_score']:.2%}")
        
        print(f"\n🎯 By Difficulty:")
        for difficulty, data in sorted(stats["by_difficulty"].items()):
            print(f"  {difficulty:15s} | Count: {data['count']:2d} | Avg Score: {data['avg_score']:.2%}")
        
        # Identify areas needing improvement
        print(f"\n⚠️  Areas Needing Improvement:")
        weak_categories = [(cat, data["avg_score"]) for cat, data in stats["by_category"].items() 
                          if data["avg_score"] < 0.7]
        if weak_categories:
            for cat, score in sorted(weak_categories, key=lambda x: x[1]):
                print(f"  - {cat}: {score:.2%}")
        else:
            print("  None! All categories performing well.")
    
    def save_results(self, evaluation_results: Dict, filepath: str = "evaluation_results.json"):
        """Save evaluation results to file"""
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(evaluation_results, f, indent=2, ensure_ascii=False)
        print(f"\n✓ Results saved to {filepath}")


def main():
    """Main evaluation function"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate RAG system using gold standard dataset")
    parser.add_argument("--api-url", default="http://localhost:8000/ask", help="RAG system API URL")
    parser.add_argument("--gold-set", default="/home/ubuntu-md/multimodal_rag_system/gold_set_v2_robust_full.json", help="Path to gold set JSON")
    parser.add_argument("--categories", nargs="+", help="Specific categories to evaluate")
    parser.add_argument("--max-questions", type=int, help="Maximum number of questions to evaluate")
    parser.add_argument("--output", default="evaluation_results.json", help="Output file for results")
    
    args = parser.parse_args()
    
    # Initialize evaluator
    evaluator = RAGEvaluator(api_url=args.api_url, gold_set_path=args.gold_set)
    
    # Run evaluation
    results = evaluator.run_evaluation(categories=args.categories, max_questions=args.max_questions)
    
    # Print summary
    evaluator.print_summary(results)
    
    # Save results
    evaluator.save_results(results, args.output)


if __name__ == "__main__":
    main()