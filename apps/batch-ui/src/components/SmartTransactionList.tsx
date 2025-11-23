/**
 * SmartTransactionList Component
 * 
 * Sophisticated UI component for displaying transaction classifications
 * with visual indicators for review states, confidence levels, and method types.
 * 
 * Part of Operation Lobotomy - Emergency Robustness Fix
 */

import React from 'react';

interface Transaction {
  id: string;
  description: string;
  category: string;
  confidence: number;
  is_ambiguous?: boolean;
  method?: 'RULE' | 'ML';
  reasons?: string[];
  source?: string;
}

interface SmartTransactionListProps {
  transactions: Transaction[];
}

// Category color mapping
const CATEGORY_COLORS: Record<string, { bg: string; text: string; border: string }> = {
  'Food': { bg: 'bg-orange-50', text: 'text-orange-700', border: 'border-orange-200' },
  'Travel': { bg: 'bg-blue-50', text: 'text-blue-700', border: 'border-blue-200' },
  'Shopping': { bg: 'bg-purple-50', text: 'text-purple-700', border: 'border-purple-200' },
  'Transport': { bg: 'bg-green-50', text: 'text-green-700', border: 'border-green-200' },
  'Financial': { bg: 'bg-red-50', text: 'text-red-700', border: 'border-red-200' },
  'REVIEW_NEEDED': { bg: 'bg-yellow-50', text: 'text-yellow-700', border: 'border-yellow-200' },
  'UNCATEGORIZED': { bg: 'bg-gray-50', text: 'text-gray-700', border: 'border-gray-200' },
  'Personal': { bg: 'bg-indigo-50', text: 'text-indigo-700', border: 'border-indigo-200' },
  'Utilities': { bg: 'bg-cyan-50', text: 'text-cyan-700', border: 'border-cyan-200' },
  'Health': { bg: 'bg-pink-50', text: 'text-pink-700', border: 'border-pink-200' },
  'Entertainment': { bg: 'bg-violet-50', text: 'text-violet-700', border: 'border-violet-200' },
  'Housing': { bg: 'bg-amber-50', text: 'text-amber-700', border: 'border-amber-200' },
};

// Default color for unknown categories
const DEFAULT_COLOR = { bg: 'bg-gray-50', text: 'text-gray-700', border: 'border-gray-200' };

const getCategoryColor = (category: string): { bg: string; text: string; border: string } => {
  return CATEGORY_COLORS[category] || DEFAULT_COLOR;
};

const SmartTransactionList: React.FC<SmartTransactionListProps> = ({ transactions }) => {
  return (
    <div className="space-y-3">
      {transactions.map((txn) => {
        const colors = getCategoryColor(txn.category);
        const isReview = txn.category === 'REVIEW_NEEDED' || txn.is_ambiguous || txn.confidence < 0.65;
        const isRule = txn.method === 'RULE';
        const isP2P = txn.category === 'Personal' || txn.category === 'P2P';
        
        return (
          <div
            key={txn.id}
            className={`
              relative rounded-lg border-2 p-4 shadow-sm transition-all
              hover:shadow-md hover:scale-[1.01]
              ${isReview ? `${colors.bg} ${colors.border} opacity-70` : `${colors.bg} ${colors.border}`}
              ${isRule ? 'ring-2 ring-green-300' : ''}
            `}
          >
            {/* Header Row */}
            <div className="flex items-start justify-between mb-2">
              <div className="flex-1">
                {/* Description */}
                <p className={`text-sm font-medium mb-1 ${isReview ? 'blur-sm' : ''}`}>
                  {txn.description}
                </p>
                
                {/* Category Badge */}
                <div className="flex items-center gap-2 flex-wrap">
                  <span className={`
                    inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium
                    ${colors.text} ${colors.bg}
                  `}>
                    {isReview ? (
                      <>
                        <span className="mr-1">⚠️</span>
                        <span>Verify</span>
                      </>
                    ) : txn.category === 'REVIEW_NEEDED' ? (
                      <>
                        <span className="mr-1">⚠️</span>
                        <span>Analysis Pending</span>
                      </>
                    ) : (
                      txn.category
                    )}
                  </span>
                  
                  {/* Method Indicator */}
                  {isRule && (
                    <span className="inline-flex items-center text-xs text-green-600 font-medium">
                      ⚡ Instant Match
                    </span>
                  )}
                  
                  {/* P2P Indicator */}
                  {isP2P && (
                    <span className="inline-flex items-center text-xs text-indigo-600">
                      👤 Person-to-Person
                    </span>
                  )}
                </div>
              </div>
            </div>
            
            {/* Confidence Bar (on hover) */}
            <div className="mt-2 group relative">
              <div className="h-1.5 bg-gray-200 rounded-full overflow-hidden">
                <div
                  className={`h-full transition-all ${
                    txn.confidence >= 0.85
                      ? 'bg-green-500'
                      : txn.confidence >= 0.65
                      ? 'bg-yellow-500'
                      : 'bg-red-500'
                  }`}
                  style={{ width: `${txn.confidence * 100}%` }}
                />
              </div>
              
              {/* Tooltip */}
              <div className="absolute bottom-full left-0 mb-2 hidden group-hover:block z-10">
                <div className="bg-gray-900 text-white text-xs rounded py-1 px-2 whitespace-nowrap">
                  Confidence: {(txn.confidence * 100).toFixed(1)}%
                  {txn.method && ` • Method: ${txn.method}`}
                </div>
              </div>
            </div>
            
            {/* Reasons (if available) */}
            {txn.reasons && txn.reasons.length > 0 && (
              <div className="mt-2 text-xs text-gray-600">
                <details className="cursor-pointer">
                  <summary className="hover:text-gray-800">View reasoning</summary>
                  <ul className="mt-1 ml-4 list-disc space-y-1">
                    {txn.reasons.slice(0, 3).map((reason, idx) => (
                      <li key={idx}>{reason}</li>
                    ))}
                  </ul>
                </details>
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
};

export default SmartTransactionList;

