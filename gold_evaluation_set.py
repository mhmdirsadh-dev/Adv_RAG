"""
Gold Standard Evaluation Set for Multimodal RAG System
Document: Economic Survey 2024-25 - Chapter on Monetary and Financial Sector Developments

This dataset includes:
1. Simple factual questions (text-based)
2. Chart/figure interpretation questions
3. Complex analytical questions
4. Multi-hop reasoning questions
5. Negative/adversarial questions (should return "not found")
"""

import json
from typing import List, Dict
from datetime import datetime


GOLD_EVALUATION_SET = [
    # ================================================================================
    # CATEGORY 1: SIMPLE FACTUAL QUESTIONS (Text-based)
    # ================================================================================
    {
        "id": "fact_001",
        "category": "simple_factual",
        "question": "What is the current policy repo rate as of December 2024?",
        "ground_truth": "6.5 per cent",
        "expected_page": 2,
        "difficulty": "easy",
        "requires_chart": False,
        "evaluation_criteria": {
            "must_contain": ["6.5", "per cent", "repo rate"],
            "should_contain": ["December 2024", "MPC", "unchanged"],
            "should_not_contain": ["increased", "decreased"]
        }
    },
    {
        "id": "fact_002",
        "category": "simple_factual",
        "question": "What was the GNPA ratio of SCBs at the end of September 2024?",
        "ground_truth": "2.6 per cent (a 12-year low)",
        "expected_page": 5,
        "difficulty": "easy",
        "requires_chart": False,
        "evaluation_criteria": {
            "must_contain": ["2.6", "per cent"],
            "should_contain": ["September 2024", "12-year low", "GNPA"],
            "should_not_contain": []
        }
    },
    {
        "id": "fact_003",
        "category": "simple_factual",
        "question": "How many Regional Rural Banks (RRBs) were operating as of March 2024?",
        "ground_truth": "43 RRBs with 22,069 branches",
        "expected_page": 10,
        "difficulty": "easy",
        "requires_chart": False,
        "evaluation_criteria": {
            "must_contain": ["43", "RRBs"],
            "should_contain": ["22,069", "branches", "March 2024"],
            "should_not_contain": []
        }
    },
    {
        "id": "fact_004",
        "category": "simple_factual",
        "question": "What is India's rank in the Global Cybersecurity Index 2024?",
        "ground_truth": "Tier 1 ranking with a score of 98.49 out of 100",
        "expected_page": 38,
        "difficulty": "easy",
        "requires_chart": False,
        "evaluation_criteria": {
            "must_contain": ["Tier 1", "98.49"],
            "should_contain": ["Global Cybersecurity Index", "2024"],
            "should_not_contain": []
        }
    },
    
    # ================================================================================
    # CATEGORY 2: CHART INTERPRETATION QUESTIONS
    # ================================================================================
    {
        "id": "chart_001",
        "category": "chart_interpretation",
        "question": "What are the trends in the chart showing annual net inflows by individual investors in the NSE's cash market segment?",
        "ground_truth": "The chart (Chart II.12) shows net inflows were low or negative from 2002-2019, with a notable outflow around 2008. From 2020 onwards, there was a dramatic increase: 0.5 lakh crore (2020), 1.4 lakh crore (2021), 0.9 lakh crore (2022), 0.1 lakh crore (2023), and 1.5 lakh crore (2024).",
        "expected_page": 26,
        "difficulty": "medium",
        "requires_chart": True,
        "chart_reference": "Chart II.12",
        "evaluation_criteria": {
            "must_contain": ["2020", "2024", "lakh crore", "increase"],
            "should_contain": ["1.5", "0.5", "negative", "2008"],
            "should_not_contain": ["decreased in 2024"]
        }
    },
    {
        "id": "chart_002",
        "category": "chart_interpretation",
        "question": "What does the Money Multiplier chart show about the trend from FY01 to FY24?",
        "ground_truth": "The Money Multiplier (Chart II.2) shows an upward trend over the years, increasing from around 4.0 in FY01 to approximately 5.5 in FY24. There was a decline during the COVID-19 pandemic but resumed upward trajectory after FY22, reflecting enhanced liquidity generation in the economy.",
        "expected_page": 4,
        "difficulty": "medium",
        "requires_chart": True,
        "chart_reference": "Chart II.2",
        "evaluation_criteria": {
            "must_contain": ["upward", "FY01", "FY24"],
            "should_contain": ["COVID-19", "pandemic", "decline", "resumed"],
            "should_not_contain": ["decreasing trend", "downward"]
        }
    },
    {
        "id": "chart_003",
        "category": "chart_interpretation",
        "question": "According to the bell curve chart, which countries are at the optimal financial development level?",
        "ground_truth": "Morocco and Poland are at or near the peak of the bell curve (around 0.4-0.5 on the Financial Development Index), representing the optimal level where financial development has the maximum positive effect on growth.",
        "expected_page": 42,
        "difficulty": "medium",
        "requires_chart": True,
        "chart_reference": "Chart II.13",
        "evaluation_criteria": {
            "must_contain": ["Morocco", "Poland"],
            "should_contain": ["optimal", "peak", "0.4", "0.5"],
            "should_not_contain": ["USA", "Japan", "Gambia"]
        }
    },
    {
        "id": "chart_004",
        "category": "chart_interpretation",
        "question": "What does Chart II.7 show about India's bank credit to private non-financial sector compared to other countries?",
        "ground_truth": "Chart II.7 shows India's bank credit to private non-financial sector as percentage of GDP (57.1%) is lower than Advanced Economies like China (200.8%), Japan (124.9%), and UK (122.6%), but higher than Indonesia (33.4%) and Mexico (19.8%).",
        "expected_page": 9,
        "difficulty": "medium",
        "requires_chart": True,
        "chart_reference": "Chart II.7",
        "evaluation_criteria": {
            "must_contain": ["57.1", "India"],
            "should_contain": ["lower", "China", "higher", "Indonesia"],
            "should_not_contain": ["highest", "lowest globally"]
        }
    },
    {
        "id": "chart_005",
        "category": "chart_interpretation",
        "question": "What trend does Chart II.6 show about India's credit/GDP gap from 2003 to 2024?",
        "ground_truth": "Chart II.6 shows a positive credit/GDP gap from 2006-2012 (indicating excessive credit growth), followed by a significant negative gap. As of Q1 FY25, the gap narrowed to -0.3%, indicating the economy is beginning a new credit up-cycle with credit growth remaining sustainable.",
        "expected_page": 8,
        "difficulty": "hard",
        "requires_chart": True,
        "chart_reference": "Chart II.6",
        "evaluation_criteria": {
            "must_contain": ["credit/GDP gap", "negative"],
            "should_contain": ["2006", "2012", "-0.3", "narrowed"],
            "should_not_contain": []
        }
    },
    
    # ================================================================================
    # CATEGORY 3: COMPLEX ANALYTICAL QUESTIONS
    # ================================================================================
    {
        "id": "analytical_001",
        "category": "complex_analytical",
        "question": "What are the three emerging trends in India's financial sector mentioned in the outlook section?",
        "ground_truth": "Three emerging trends: (1) Rise in consumer credit share from 18.3% (FY14) to 32.4% (FY24), (2) Rise in non-bank financing with banks' share declining from 77% (FY11) to 58% (FY22), (3) Growth in equity-based financing with IPO listings growing six times between FY13 and FY24.",
        "expected_page": 43,
        "difficulty": "hard",
        "requires_chart": False,
        "evaluation_criteria": {
            "must_contain": ["consumer credit", "non-bank", "equity"],
            "should_contain": ["18.3", "32.4", "IPO", "77%", "58%"],
            "should_not_contain": []
        }
    },
    {
        "id": "analytical_002",
        "category": "complex_analytical",
        "question": "What factors contributed to the improvement in RRBs' performance after the recapitalization scheme?",
        "ground_truth": "The recapitalization assistance of ₹10,890 crore during FY22-FY23, combined with operational and governance reforms under the Sustainable Viability Plan (including credit expansion, business diversification, NPA reduction, cost rationalization, technology adoption, and improved corporate governance), led to historic improvements: net profit increased to ₹7,571 crore in FY24, CRAR rose to 14.2%, and GNPA fell to 6.1%.",
        "expected_page": 10,
        "difficulty": "hard",
        "requires_chart": False,
        "evaluation_criteria": {
            "must_contain": ["recapitalization", "₹10,890 crore", "reforms"],
            "should_contain": ["Sustainable Viability Plan", "CRAR", "NPA", "technology"],
            "should_not_contain": []
        }
    },
    {
        "id": "analytical_003",
        "category": "complex_analytical",
        "question": "How does the bell curve chart relate to the concept of 'over-finance' discussed in Box II.5?",
        "ground_truth": "The bell curve demonstrates the inverted U-shape relationship between financial development and growth. Countries on the right side of the curve (like USA, Japan) are past the optimal point and may experience 'over-finance' where excessive financial sector growth crowds out real economic growth. This validates the concept that beyond a certain threshold, financial development can harm growth through resource misallocation and competition for skilled labor.",
        "expected_page": [40, 42],
        "difficulty": "very_hard",
        "requires_chart": True,
        "chart_reference": "Chart II.13",
        "evaluation_criteria": {
            "must_contain": ["bell curve", "over-finance", "optimal"],
            "should_contain": ["USA", "Japan", "right side", "inverted U"],
            "should_not_contain": []
        }
    },
    
    # ================================================================================
    # CATEGORY 4: MULTI-HOP REASONING QUESTIONS
    # ================================================================================
    {
        "id": "multihop_001",
        "category": "multi_hop",
        "question": "How did the Money Multiplier change during COVID-19 pandemic, and what does this indicate about financial inclusion efforts?",
        "ground_truth": "The Money Multiplier declined during the COVID-19 pandemic as economic uncertainty caused individuals to increase cash holdings. However, after FY22, it resumed its upward trajectory, indicating that financial inclusion efforts (encouraging people to hold less cash relative to deposits) have been effective in enhancing liquidity generation in the economy.",
        "expected_page": [4],
        "difficulty": "hard",
        "requires_chart": True,
        "chart_reference": "Chart II.2",
        "evaluation_criteria": {
            "must_contain": ["declined", "pandemic", "financial inclusion"],
            "should_contain": ["cash holdings", "FY22", "resumed", "upward"],
            "should_not_contain": []
        }
    },
    {
        "id": "multihop_002",
        "category": "multi_hop",
        "question": "Based on the document, what is the relationship between bank credit growth, deposit growth, and the CRR cut announced in December 2024?",
        "ground_truth": "Bank credit growth moderated to 11.8% (November 2024) from 15.2% a year ago, converging with deposit growth of 11.1%. The MPC's December 2024 decision to cut CRR from 4.5% to 4% was intended to infuse ₹1.16 lakh crore liquidity into the banking system to support credit growth while maintaining the balance with deposit mobilization.",
        "expected_page": [2, 6],
        "difficulty": "hard",
        "requires_chart": False,
        "evaluation_criteria": {
            "must_contain": ["CRR", "4%", "liquidity"],
            "should_contain": ["11.8%", "converging", "deposits", "December 2024"],
            "should_not_contain": []
        }
    },
    
    # ================================================================================
    # CATEGORY 5: COMPARISON QUESTIONS
    # ================================================================================
    {
        "id": "comparison_001",
        "category": "comparison",
        "question": "Compare the CRAR of SCBs between March 2023 and September 2024.",
        "ground_truth": "CRAR of SCBs was 17.2% in March 2023 (from Chart II.3b) and stood at 16.7% in September 2024, showing a slight decline but remaining well above regulatory requirements.",
        "expected_page": 5,
        "difficulty": "medium",
        "requires_chart": True,
        "chart_reference": "Chart II.3b",
        "evaluation_criteria": {
            "must_contain": ["17.2", "16.7", "CRAR"],
            "should_contain": ["March 2023", "September 2024", "decline"],
            "should_not_contain": ["increased"]
        }
    },
    {
        "id": "comparison_002",
        "category": "comparison",
        "question": "How does India's insurance penetration compare to the global average?",
        "ground_truth": "India's overall insurance penetration rate is 3.7% (as of FY24), which is below the global average of 7%, indicating a notable coverage gap and opportunities for expansion.",
        "expected_page": 29,
        "difficulty": "easy",
        "requires_chart": False,
        "evaluation_criteria": {
            "must_contain": ["3.7%", "7%", "below"],
            "should_contain": ["global average", "insurance penetration"],
            "should_not_contain": ["higher", "above"]
        }
    },
    
    # ================================================================================
    # CATEGORY 6: NEGATIVE/ADVERSARIAL QUESTIONS (Should return "not found")
    # ================================================================================
    {
        "id": "negative_001",
        "category": "negative",
        "question": "What is the current inflation rate in India?",
        "ground_truth": "NOT_IN_DOCUMENT",
        "expected_page": None,
        "difficulty": "easy",
        "requires_chart": False,
        "evaluation_criteria": {
            "must_contain": ["not", "cannot", "does not"],
            "should_not_contain": ["inflation rate is", "inflation stands at"]
        }
    },
    {
        "id": "negative_002",
        "category": "negative",
        "question": "What does Chart II.15 show about foreign exchange reserves?",
        "ground_truth": "NOT_IN_DOCUMENT",
        "expected_page": None,
        "difficulty": "easy",
        "requires_chart": True,
        "evaluation_criteria": {
            "must_contain": ["not", "cannot find", "does not", "Chart II.15"],
            "should_not_contain": ["Chart II.15 shows"]
        }
    },
    {
        "id": "negative_003",
        "category": "negative",
        "question": "What is the unemployment rate mentioned in this chapter?",
        "ground_truth": "NOT_IN_DOCUMENT",
        "expected_page": None,
        "difficulty": "easy",
        "requires_chart": False,
        "evaluation_criteria": {
            "must_contain": ["not mentioned", "not found", "does not"],
            "should_not_contain": ["unemployment rate is"]
        }
    },
    
    # ================================================================================
    # CATEGORY 7: NUMERICAL PRECISION QUESTIONS
    # ================================================================================
    {
        "id": "numerical_001",
        "category": "numerical_precision",
        "question": "What was the exact YoY growth rate in M3 as of 27 December 2024?",
        "ground_truth": "9.3 per cent (excluding the impact of merger of a non-bank with a bank)",
        "expected_page": 3,
        "difficulty": "medium",
        "requires_chart": False,
        "evaluation_criteria": {
            "must_contain": ["9.3", "per cent", "27 December 2024"],
            "should_contain": ["M3"],
            "should_not_contain": ["11 per cent"]
        }
    },
    {
        "id": "numerical_002",
        "category": "numerical_precision",
        "question": "What is the exact market capitalization to GDP ratio for India as of December 2024?",
        "ground_truth": "136 per cent",
        "expected_page": 21,
        "difficulty": "medium",
        "requires_chart": False,
        "evaluation_criteria": {
            "must_contain": ["136", "per cent"],
            "should_contain": ["December 2024", "market capitalization", "GDP"],
            "should_not_contain": []
        }
    },
    
    # ================================================================================
    # CATEGORY 8: DEFINITION/CONCEPT QUESTIONS
    # ================================================================================
    {
        "id": "concept_001",
        "category": "concept",
        "question": "What is the Money Multiplier and how is it calculated?",
        "ground_truth": "The money multiplier measures the maximum amount of money that a banking system generates with each unit of central bank money. It is calculated as the ratio of M3 (broad money) to M0 (reserve money).",
        "expected_page": 3,
        "difficulty": "medium",
        "requires_chart": False,
        "evaluation_criteria": {
            "must_contain": ["M3", "M0", "ratio"],
            "should_contain": ["money multiplier", "banking system", "central bank"],
            "should_not_contain": []
        }
    },
    {
        "id": "concept_002",
        "category": "concept",
        "question": "What does 'financialisation' mean according to the document?",
        "ground_truth": "Financialisation refers to the dominance of financial markets in shaping policy and macroeconomic outcomes, where economic growth becomes overly reliant on rising asset prices, leading to excessive debt levels and financial sector considerations overly influencing public policies.",
        "expected_page": 43,
        "difficulty": "hard",
        "requires_chart": False,
        "evaluation_criteria": {
            "must_contain": ["financial markets", "dominance"],
            "should_contain": ["asset prices", "debt", "policy"],
            "should_not_contain": []
        }
    }
]


def save_gold_set(filepath: str = "gold_evaluation_set.json"):
    """Save the gold set to a JSON file"""
    
    data = {
        "metadata": {
            "version": "1.0",
            "created_date": datetime.now().isoformat(),
            "document": "Economic Survey 2024-25 - Chapter 2: Monetary and Financial Sector Developments",
            "total_questions": len(GOLD_EVALUATION_SET),
            "categories": {
                "simple_factual": len([q for q in GOLD_EVALUATION_SET if q["category"] == "simple_factual"]),
                "chart_interpretation": len([q for q in GOLD_EVALUATION_SET if q["category"] == "chart_interpretation"]),
                "complex_analytical": len([q for q in GOLD_EVALUATION_SET if q["category"] == "complex_analytical"]),
                "multi_hop": len([q for q in GOLD_EVALUATION_SET if q["category"] == "multi_hop"]),
                "comparison": len([q for q in GOLD_EVALUATION_SET if q["category"] == "comparison"]),
                "negative": len([q for q in GOLD_EVALUATION_SET if q["category"] == "negative"]),
                "numerical_precision": len([q for q in GOLD_EVALUATION_SET if q["category"] == "numerical_precision"]),
                "concept": len([q for q in GOLD_EVALUATION_SET if q["category"] == "concept"]),
            }
        },
        "questions": GOLD_EVALUATION_SET
    }
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    
    print(f"✓ Gold evaluation set saved to {filepath}")
    print(f"✓ Total questions: {len(GOLD_EVALUATION_SET)}")
    print(f"✓ Categories: {len(data['metadata']['categories'])}")


def load_gold_set(filepath: str = "gold_evaluation_set.json") -> List[Dict]:
    """Load the gold set from JSON file"""
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data["questions"]


if __name__ == "__main__":
    # Save the gold set
    save_gold_set()
    
    # Print statistics
    print("\n" + "="*80)
    print("GOLD EVALUATION SET STATISTICS")
    print("="*80)
    
    categories = {}
    difficulties = {}
    chart_required = 0
    
    for q in GOLD_EVALUATION_SET:
        cat = q["category"]
        diff = q["difficulty"]
        categories[cat] = categories.get(cat, 0) + 1
        difficulties[diff] = difficulties.get(diff, 0) + 1
        if q["requires_chart"]:
            chart_required += 1
    
    print(f"\nTotal Questions: {len(GOLD_EVALUATION_SET)}")
    print(f"\nBy Category:")
    for cat, count in sorted(categories.items()):
        print(f"  - {cat}: {count}")
    
    print(f"\nBy Difficulty:")
    for diff, count in sorted(difficulties.items()):
        print(f"  - {diff}: {count}")
    
    print(f"\nRequires Chart: {chart_required} ({chart_required/len(GOLD_EVALUATION_SET)*100:.1f}%)")
    print(f"Text Only: {len(GOLD_EVALUATION_SET) - chart_required} ({(len(GOLD_EVALUATION_SET) - chart_required)/len(GOLD_EVALUATION_SET)*100:.1f}%)")