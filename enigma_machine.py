import string
import random

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

class Rotor:
    def __init__(self, name, wiring, notch):
        self.name = name
        self.wiring = wiring
        self.notch = notch
        self.position = 0
        self.ring_setting = 0

    def set_position(self, pos):
        if isinstance(pos, str):
            self.position = ALPHABET.index(pos)
        else:
            self.position = pos

    def set_ring_setting(self, setting):
        if isinstance(setting, str):
            self.ring_setting = ALPHABET.index(setting)
        else:
            self.ring_setting = setting

    def step(self):
        """Steps the rotor and returns True if the next rotor should also step (notch engagement)."""
        at_notch = ALPHABET[self.position] == self.notch
        self.position = (self.position + 1) % 26
        return at_notch

    def forward(self, char):
        # Apply offset based on position and ring setting
        offset = (self.position - self.ring_setting) % 26
        
        # Input character index
        c_idx = ALPHABET.index(char)
        
        # Shift to rotor wiring entry point
        entry_idx = (c_idx + offset) % 26
        
        # Run through wiring
        wired_char = self.wiring[entry_idx]
        
        # Shift back from wiring exit point
        exit_idx = (ALPHABET.index(wired_char) - offset) % 26
        
        return ALPHABET[exit_idx]

    def backward(self, char):
        offset = (self.position - self.ring_setting) % 26
        c_idx = ALPHABET.index(char)
        entry_idx = (c_idx + offset) % 26
        
        # Find index in wiring
        wired_char = ALPHABET[entry_idx]
        wiring_idx = self.wiring.index(wired_char)
        
        exit_idx = (wiring_idx - offset) % 26
        return ALPHABET[exit_idx]

class Reflector:
    def __init__(self, name, wiring):
        self.name = name
        self.wiring = wiring

    def reflect(self, char):
        return self.wiring[ALPHABET.index(char)]

class Plugboard:
    def __init__(self, connections=None):
        self.mapping = {c: c for c in ALPHABET}
        if connections:
            for a, b in connections:
                self.mapping[a] = b
                self.mapping[b] = a

    def swap(self, char):
        return self.mapping[char]

class EnigmaMachine:
    # Historical Rotor Wirings
    ROTORS = {
        "I":   ("EKMFLGDQVZNTOWYHXUSPAIBRCJ", "Q"),
        "II":  ("AJDKSIRUXBLHWTMCQGZNPYFVOE", "E"),
        "III": ("BDFHJLCPRTXVZNYEIWGAKMUSQO", "V"),
        "IV":  ("ESOVPZJAYQUIRHXLNFTGKDCMWB", "J"),
        "V":   ("VZBRGITYUPSDNHLXAWMJQOFECK", "Z"),
    }
    
    REFLECTORS = {
        "B": "YRUHQSLDPXNGOKMIEBFZCWVJAT",
        "C": "FVPJIAOYEDRZXWGCTKUQSBNMHL"
    }

    def __init__(self, rotors=("I", "II", "III"), reflector="B", positions=("A", "A", "A"), rings=("A", "A", "A"), plugboard_pairs=[]):
        self.num_rotors = len(rotors)
        
        self.right_rotor = Rotor("R", *self.ROTORS[rotors[-1]])
        if self.num_rotors >= 2:
            self.middle_rotor = Rotor("M", *self.ROTORS[rotors[-2]])
        else:
            self.middle_rotor = None
            
        if self.num_rotors == 3:
            self.left_rotor = Rotor("L", *self.ROTORS[rotors[-3]])
        else:
            self.left_rotor = None
            
        self.reflector = Reflector(reflector, self.REFLECTORS[reflector])
        self.plugboard = Plugboard(plugboard_pairs)
        self.rotors_tuple = rotors
        self.positions_str = "".join(positions)
        self.plugboard_pairs = plugboard_pairs

        self.right_rotor.set_position(positions[-1])
        self.right_rotor.set_ring_setting(rings[-1])
        
        if self.middle_rotor:
            self.middle_rotor.set_position(positions[-2])
            self.middle_rotor.set_ring_setting(rings[-2])
            
        if self.left_rotor:
            self.left_rotor.set_position(positions[-3])
            self.left_rotor.set_ring_setting(rings[-3])

    def step_rotors(self):
        # Enigma double-stepping anomaly
        right_at_notch = self.right_rotor.step()

        if self.num_rotors >= 2:
            mid_at_notch = ALPHABET[self.middle_rotor.position] == self.middle_rotor.notch
            if mid_at_notch:
                self.middle_rotor.step()
                if self.left_rotor:
                    self.left_rotor.step()
            elif right_at_notch:
                self.middle_rotor.step()

    def encrypt_char(self, char, generate_cot=False):
        if char not in ALPHABET:
            return char, ""

        self.step_rotors()

        cot = []
        
        # 1. Plugboard
        pb_fwd = self.plugboard.swap(char)
        if generate_cot:
            cot.append(f"S 1 (P): {char} -> {pb_fwd}")

        # 2. Rotors Forward (Right to Left)
        r_fwd = self.right_rotor.forward(pb_fwd)
        if generate_cot:
            cot.append(f"S 2 (R R F): {pb_fwd} -> {r_fwd}")
            
        curr_fwd = r_fwd
        
        if self.middle_rotor:
            m_fwd = self.middle_rotor.forward(curr_fwd)
            if generate_cot:
                cot.append(f"S 3 (R M F): {curr_fwd} -> {m_fwd}")
            curr_fwd = m_fwd
            
        if self.left_rotor:
            l_fwd = self.left_rotor.forward(curr_fwd)
            if generate_cot:
                cot.append(f"S 4 (R L F): {curr_fwd} -> {l_fwd}")
            curr_fwd = l_fwd

        # 3. Reflector
        ref = self.reflector.reflect(curr_fwd)
        if generate_cot:
            cot.append(f"S 5 (R): {curr_fwd} -> {ref}")

        # 4. Rotors Backward (Left to Right)
        curr_rev = ref
        
        if self.left_rotor:
            l_rev = self.left_rotor.backward(curr_rev)
            if generate_cot:
                cot.append(f"S 6 (R L R): {curr_rev} -> {l_rev}")
            curr_rev = l_rev
            
        if self.middle_rotor:
            m_rev = self.middle_rotor.backward(curr_rev)
            if generate_cot:
                cot.append(f"S 7 (R M R): {curr_rev} -> {m_rev}")
            curr_rev = m_rev
            
        r_rev = self.right_rotor.backward(curr_rev)
        if generate_cot:
            cot.append(f"S 8 (R R R): {curr_rev} -> {r_rev}")

        # 5. Plugboard
        out = self.plugboard.swap(r_rev)
        if generate_cot:
            cot.append(f"S 9 (P): {r_rev} -> {out}")

        cot_str = "\n".join(cot)
        return out, cot_str

    def encrypt_text(self, text):
        res = []
        for c in text.upper():
            out, _ = self.encrypt_char(c)
            res.append(out)
        return "".join(res)

def generate_enigma_cot_dataset_sample(seed=None, num_rotors=3):
    rng = random.Random(seed) if seed is not None else random
    # Random configuration
    rotors = rng.sample(["I", "II", "III", "IV", "V"], num_rotors)
    reflector = "B"
    positions = [rng.choice(ALPHABET) for _ in range(num_rotors)]
    rings = ["A" for _ in range(num_rotors)]
    
    # 2 random plugboard pairs
    shuffled = list(ALPHABET)
    rng.shuffle(shuffled)
    pb = [(shuffled[0], shuffled[1]), (shuffled[2], shuffled[3])]
    
    char = rng.choice(ALPHABET)
    
    machine = EnigmaMachine(rotors=rotors, reflector=reflector, positions=positions, rings=rings, plugboard_pairs=pb)
    
    # Format config header
    r_str = f"[{', '.join(rotors)}]"
    p_str = f"[{', '.join(positions)}]"
    pb_str = f"[{pb[0][0]}-{pb[0][1]}, {pb[1][0]}-{pb[1][1]}]"
    
    config_str = f"Config: Rotors {r_str}, Pos {p_str}, Plugboard {pb_str}"
    
    out_char, cot = machine.encrypt_char(char, generate_cot=True)
    
    full_target = f"<thinking>\n{cot}\n</thinking>\nOutput: {out_char}"
    full_prompt = f"{config_str}\nInput: {char} [BOS] "
    
    return full_prompt, full_target, full_prompt + full_target + " [EOS]"

if __name__ == "__main__":
    print("Testing Enigma Simulator...")
    # Standard Wikipedia test case (Enigma M3)
    # Rotors I, II, III, Reflector B, Rings AAA, Start AAAAA, Plugboard None
    m = EnigmaMachine(rotors=("I", "II", "III"), reflector="B", positions=("A", "A", "A"))
    print("Input: AAAAA")
    print("Output:", m.encrypt_text("AAAAA")) # Expected: BDZGO
    
    print("\nSample CoT Generation:")
    prompt, target, full = generate_enigma_cot_dataset_sample()
    print(prompt)
    print(target)
