import collections
import pickle

class SimpleBPETokenizer:
    """
    Implements the Byte Pair Encoding (BPE) algorithm from scratch.
    """
    def __init__(self, vocab_size=5000, unk_token='<UNK>'):
        self.vocab_size = vocab_size
        self.unk_token = unk_token
        self.merges = {}
        self.token_to_id = {}
        self.id_to_token = {}

    def get_token_frequencies(self, text_data):
        """Initial count of individual words (sequences of characters)."""
        word_freqs = collections.defaultdict(int)
        for text in text_data:
            
            words = str(text).split()
            for word in words:
                # e.g., ('h', 'e', 'l', 'l', 'o', '</w>')
                word_freqs[tuple(word) + ('</w>',)] += 1
        return word_freqs

    def compute_pair_frequencies(self, word_freqs):
        """Counts the frequency of all adjacent token pairs across all words."""
        pair_freqs = collections.defaultdict(int)
        for word, freq in word_freqs.items():
            for i in range(len(word) - 1):
                pair_freqs[(word[i], word[i+1])] += freq
        return pair_freqs

    def replace_pair(self, word_freqs, pair_to_merge, new_token):
        """Applies a single merge operation to all words."""
        new_word_freqs = {}
        pair_a, pair_b = pair_to_merge

        for word, freq in word_freqs.items():
            new_word = []
            i = 0
            while i < len(word):
                try:
                    # Check for the target pair
                    if word[i] == pair_a and word[i+1] == pair_b:
                        new_word.append(new_token)
                        i += 2 # Skip both parts of the pair
                    else:
                        new_word.append(word[i])
                        i += 1
                except IndexError:
                    new_word.append(word[i])
                    i += 1
            new_word_freqs[tuple(new_word)] = freq
        return new_word_freqs

    def train(self, text_data):
        """Trains the BPE model iteratively."""
        word_freqs = self.get_token_frequencies(text_data)
        
        
        initial_vocab = set()
        for word in word_freqs:
            initial_vocab.update(word)

        vocab = sorted(list(initial_vocab))

        
        while len(vocab) < self.vocab_size:
            pair_freqs = self.compute_pair_frequencies(word_freqs)
            if not pair_freqs:
                break

            
            most_frequent_pair = max(pair_freqs, key=pair_freqs.get)
            
            pair_a, pair_b = most_frequent_pair
            new_token = pair_a + pair_b

            if new_token in vocab:
                break
            
            
            self.merges[most_frequent_pair] = new_token
            vocab.append(new_token)
            
            
            word_freqs = self.replace_pair(word_freqs, most_frequent_pair, new_token)
        
       
        final_vocab = vocab + [self.unk_token]
        self.token_to_id = {token: i for i, token in enumerate(final_vocab)}
        self.id_to_token = {i: token for token, i in self.token_to_id.items()}
        print(f"BPE Training complete. Final vocabulary size: {len(final_vocab)}")

    def encode(self, text):
        """Tokenizes a string using the trained BPE merges."""
        tokens = []
        for word in str(text).split():
            word_tokens = list(word) + ['</w>']
            
            
            for pair, new_token in self.merges.items():
                pair_a, pair_b = pair
                
                
                i = 0
                while i < len(word_tokens) - 1:
                    if word_tokens[i] == pair_a and word_tokens[i+1] == pair_b:
                        word_tokens[i:i+2] = [new_token]
                    else:
                        i += 1
            
            
            for token in word_tokens:
                token_id = self.token_to_id.get(token, self.token_to_id.get(self.unk_token))
                tokens.append(token_id)
                
        return tokens

    def save(self, filepath):
        """Saves the trained tokenizer model to a file using pickle."""
        model_data = {
            'vocab_size': self.vocab_size,
            'unk_token': self.unk_token,
            'merges': self.merges,
            'token_to_id': self.token_to_id,
            'id_to_token': self.id_to_token,
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)

    @classmethod
    def load(cls, filepath):
        """Loads a trained tokenizer model from a file."""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        tokenizer = cls(vocab_size=model_data['vocab_size'], unk_token=model_data['unk_token'])
        tokenizer.merges = model_data['merges']
        tokenizer.token_to_id = model_data['token_to_id']
        tokenizer.id_to_token = model_data['id_to_token']
        return tokenizer