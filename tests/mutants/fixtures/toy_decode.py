EOS = 9
VOCAB_SIZE = 16


def generate(prompt, max_new_tokens):
    token = prompt[-1]
    position = len(prompt)
    generated = []
    for _ in range(max_new_tokens):
        token = (token + position + 1) % VOCAB_SIZE
        generated.append(token)
        if token == EOS:
            break
        position += 1
    return generated
