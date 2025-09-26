
def calculate_jaccard_similarity(bpe_tokens, gt_tokens):
    """
    Calculates Jaccard Similarity between two sets of tokens.
    (Vocab Overlap)
    """
    set_bpe = set(bpe_tokens)
    set_gt = set(gt_tokens)
    intersection = len(set_bpe.intersection(set_gt))
    union = len(set_bpe.union(set_gt))
    if union == 0:
        return 0.0
    return intersection / union

def calculate_compression_ratio(raw_text, bpe_tokens):
    """
    Calculates the Compression Ratio.
    Ratio = (Total Characters) / (Total Tokens)
    """
    if not bpe_tokens:
        return 0.0
    char_count = len(str(raw_text).replace(' ', '')) # Count non-whitespace chars
    token_count = len(bpe_tokens)
    return char_count / token_count

def calculate_boundary_accuracy(raw_text, bpe_tokens, gt_tokens):
    """
    Calculates the Boundary Accuracy by comparing split points.
    1. Reconstruct character indices for all token boundaries (splits)
    2. Compare how many BPE boundaries match GT boundaries
    """
    text = str(raw_text).replace(' ', '') 
    
    def get_boundaries(tokens):
        """Gets the cumulative index of token boundaries."""
        boundaries = {0} # Start boundary
        current_index = 0
        for token in tokens:
            
            token = token.replace('</w>', '') 
            current_index += len(token)
            boundaries.add(current_index)
        return boundaries

    bpe_boundaries = get_boundaries(bpe_tokens)
    gt_boundaries = get_boundaries(gt_tokens)

    
    matching_boundaries = bpe_boundaries.intersection(gt_boundaries)
    
    
    if len(gt_boundaries) <= 1: 
        return 0.0
        
    accuracy = (len(matching_boundaries) - 1) / (len(gt_boundaries) - 1)
    
    return accuracy

def analyze_oov_rate(bpe_vocab, gt_words):
    """
    Calculates the OOV rate of ground truth words that are not in the BPE vocabulary.
    This uses the list of professional GT words, not the GT tokens.
    """
    if not gt_words:
        return 0.0
        
    bpe_vocab_set = set(bpe_vocab)
    oov_count = 0
    total_words = len(gt_words)
    
    for word in gt_words:
       
        if word not in bpe_vocab_set:
            oov_count += 1
            
    return oov_count / total_words