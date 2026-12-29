"""
Chapter 15b Data Curator: Real Estate Lease Generator
Produces dynamic infinite batches of unstructured variables and 
target narrative contracts for the Information Extraction model.
"""

import jax.numpy as jnp
import random

class Tokenizer:
    def __init__(self):
        # 1. Static Boilerplate Contract Words
        self.static_words = [
            "This", "Residential", "Lease", "Agreement", "is", "made", "and", "entered",
            "into", "by", "between", "(hereinafter", "referred", "to", "as", "'Landlord')",
            "'Tenant').", "The", "Landlord", "agrees", "lease", "the", "Tenant",
            "property", "located", "at", "term", "of", "this", "shall", "commence", "on",
            "terminate", "pay", "a", "monthly", "rent", "due", "first", "each", "month.",
            "A", "security", "deposit", "required", "prior", "move-in.", "In", "event",
            "late", "payment,", "fee", "will", "be", "assessed.", "has", "strict", "pet",
            "policy:", "Either", "party", "may", "agreement", "with", "written", "notice.",
            ".", ","
        ]
        
        # 2. Linguistic Context Mini-Templates (For Encoder Disambiguation)
        self.context_words = [
            "landlord", "is", "tenant", "property", "starts", "ends", "are",
            "rent", "deposit", "late", "fee", "pets", "notice"
        ]

        # 3. Dynamic Variables Pools
        self.names = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis", "Rodriguez", "Martinez", "Hernandez", "Lopez", "Gonzalez", "Wilson", "Anderson", "Thomas", "Taylor", "Moore", "Jackson", "Martin", "Lee", "Perez", "Thompson", "White", "Harris", "Sanchez", "Clark", "Ramirez", "Lewis", "Robinson"]
        self.addresses = [f"{i}_Main_St" for i in range(100, 150)] + [f"{i}_Oak_Ave" for i in range(200, 250)]
        self.dates = [f"Jan_{i}_2025" for i in range(1, 29)] + [f"Feb_{i}_2026" for i in range(1, 29)]
        self.monies = [f"${i}" for i in range(500, 5000, 100)]
        self.fees = [f"${i}" for i in range(25, 250, 25)]
        self.policies = ["Allowed", "Prohibited", "Cats_Only", "Dogs_Only"]
        self.notices = ["30_Days", "60_Days", "90_Days", "14_Days"]
        
        # Delimiters and flags
        self.flags = ["|", "N/A"]
        self.special_tokens = ["<PAD>", "<BOS>", "<EOS>", "<SEP>"]
        
        # Deduplicate and build vocab
        vocab_set = set(self.static_words + self.context_words + self.names + 
                        self.addresses + self.dates + self.monies + self.fees + 
                        self.policies + self.notices + self.flags + self.special_tokens)
        self.vocab = sorted(list(vocab_set))
        self.str2id = {s: i for i, s in enumerate(self.vocab)}
        self.id2str = {i: s for i, s in enumerate(self.vocab)}
        
        self.pad_id = self.str2id["<PAD>"]
        self.bos_id = self.str2id["<BOS>"]
        self.eos_id = self.str2id["<EOS>"]
        self.sep_id = self.str2id["<SEP>"]

    def encode(self, words):
        return [self.str2id.get(w, self.pad_id) for w in words]

    def decode(self, ids):
        return " ".join([self.id2str.get(int(i), "") for i in ids if i not in [self.pad_id, self.bos_id, self.eos_id, self.sep_id]])

# Initialize singleton tokenizer to share across modules
tokenizer = Tokenizer()

def generate_contract_batch(batch_size, max_enc_len, max_dec_len):
    enc_inputs, dec_inputs, dec_targets, dec_masks = [], [], [], []
    
    for _ in range(batch_size):
        # 1. Sample Data
        landlord = random.choice(tokenizer.names)
        tenant = random.choice(tokenizer.names)
        while tenant == landlord: tenant = random.choice(tokenizer.names) # Ensure distinct names
        
        address = random.choice(tokenizer.addresses)
        rent = random.choice(tokenizer.monies)
        deposit = random.choice(tokenizer.monies)
        start_date = random.choice(tokenizer.dates)
        end_date = random.choice(tokenizer.dates)
        fee = random.choice(tokenizer.fees)
        policy = random.choice(tokenizer.policies)
        notice = random.choice(tokenizer.notices)
        
        data_dict = {
            "landlord": landlord, "tenant": tenant, "address": address,
            "rent": rent, "deposit": deposit, "start_date": start_date,
            "end_date": end_date, "fee": fee, "policy": policy, "notice": notice
        }
        
        # 2. High Dropout Rate (Drop 1-3 fields randomly)
        num_drop = random.choice([0, 1, 2, 3])
        keys = list(data_dict.keys())
        if num_drop > 0:
            dropped_keys = random.sample(keys, num_drop)
            for k in dropped_keys:
                data_dict[k] = "N/A"
                
        # 3. Build Bag-of-Words with Linguistic Context
        context_phrases = []
        if data_dict["landlord"] != "N/A": context_phrases.append(["landlord", "is", data_dict["landlord"]])
        if data_dict["tenant"] != "N/A": context_phrases.append(["tenant", "is", data_dict["tenant"]])
        if data_dict["address"] != "N/A": context_phrases.append(["property", "is", data_dict["address"]])
        if data_dict["rent"] != "N/A": context_phrases.append(["rent", "is", data_dict["rent"]])
        if data_dict["deposit"] != "N/A": context_phrases.append(["deposit", "is", data_dict["deposit"]])
        if data_dict["start_date"] != "N/A": context_phrases.append(["starts", "on", data_dict["start_date"]])
        if data_dict["end_date"] != "N/A": context_phrases.append(["ends", "on", data_dict["end_date"]])
        if data_dict["fee"] != "N/A": context_phrases.append(["late", "fee", "is", data_dict["fee"]])
        if data_dict["policy"] != "N/A": context_phrases.append(["pets", "are", data_dict["policy"]])
        if data_dict["notice"] != "N/A": context_phrases.append(["notice", "is", data_dict["notice"]])
        
        random.shuffle(context_phrases)
        
        input_words = []
        for i, phrase in enumerate(context_phrases):
            input_words.extend(phrase)
            if i < len(context_phrases) - 1:
                input_words.append("|")
                
        # 4. Build Strict Legal Narrative
        target_words = [
            "This", "Residential", "Lease", "Agreement", "is", "made", "and", "entered", "into", "by", "and", "between",
            data_dict["landlord"], ",", "(hereinafter", "referred", "to", "as", "'Landlord')", "and",
            data_dict["tenant"], ",", "(hereinafter", "referred", "to", "as", "'Tenant').",
            "The", "Landlord", "agrees", "to", "lease", "to", "the", "Tenant", "the", "property", "located", "at", data_dict["address"], ".",
            "The", "term", "of", "this", "lease", "shall", "commence", "on", data_dict["start_date"], "and", "terminate", "on", data_dict["end_date"], ".",
            "The", "Tenant", "agrees", "to", "pay", "a", "monthly", "rent", "of", data_dict["rent"], ",", "due", "on", "the", "first", "of", "each", "month.",
            "A", "security", "deposit", "of", data_dict["deposit"], "is", "required", "prior", "to", "move-in.",
            "In", "the", "event", "of", "late", "payment,", "a", "late", "fee", "of", data_dict["fee"], "will", "be", "assessed.",
            "The", "property", "has", "a", "strict", "pet", "policy:", data_dict["policy"], ".",
            "Either", "party", "may", "terminate", "this", "agreement", "with", "a", data_dict["notice"], "written", "notice."
        ]
        
        # 5. Encoding
        enc_seq = tokenizer.encode(input_words)
        enc_seq = enc_seq[:max_enc_len] + [tokenizer.pad_id] * max(0, max_enc_len - len(enc_seq))
        
        dec_seq = [tokenizer.sep_id] + tokenizer.encode(target_words) + [tokenizer.eos_id]
        dec_in = dec_seq[:-1]
        dec_out = dec_seq[1:]
        
        # 6. Gradient Masking (Float32 to prevent truncation)
        dec_mask = []
        for word in target_words + ["<EOS>"]: 
            if word in tokenizer.names + tokenizer.addresses + tokenizer.dates + tokenizer.monies + tokenizer.fees + tokenizer.policies + tokenizer.notices + tokenizer.flags:
                dec_mask.append(10.0) # Multiply gradient by 10
            else:
                dec_mask.append(0.5)  # Reduce static scaffolding gradient
                
        dec_in = dec_in[:max_dec_len] + [tokenizer.pad_id] * max(0, max_dec_len - len(dec_in))
        dec_out = dec_out[:max_dec_len] + [tokenizer.pad_id] * max(0, max_dec_len - len(dec_out))
        dec_mask = dec_mask[:max_dec_len] + [0.0] * max(0, max_dec_len - len(dec_mask))
        
        enc_inputs.append(enc_seq)
        dec_inputs.append(dec_in)
        dec_targets.append(dec_out)
        dec_masks.append(dec_mask)
        
    return jnp.array(enc_inputs, dtype=jnp.int32), jnp.array(dec_inputs, dtype=jnp.int32), jnp.array(dec_targets, dtype=jnp.int32), jnp.array(dec_masks, dtype=jnp.float32)

if __name__ == "__main__":
    # Test generation
    print("Testing Contract Generator...\n")
    enc, dec_in, dec_out, mask = generate_contract_batch(1, 64, 160)
    
    print("RAW INPUT (Encoder):")
    print(tokenizer.decode(enc[0]))
    
    print("\nTARGET NARRATIVE:")
    print(tokenizer.decode(dec_out[0]))
