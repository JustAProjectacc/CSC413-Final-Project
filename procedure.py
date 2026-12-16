import random
import math
import torch
import sys

import pickle

INFERENCE = False # true for inference only, false for training
USE_EXISTING = True # true to use existing model, false to make new model that replaces old model
REPORT_VALID_AND_TEST = True # true for reporting validation and test loss
GIVE_EXAMPLE = False # true to give examples of good outputs
FIND_EXACT_MATCHS = False # true to find examples of exact matchs between prediction and actual output

if __name__ == "__main__":
    with open("vocab_and_pairs.pkl", "rb") as f:
        X, p = pickle.load(f)
    # args = sys.argv[1:]
    # if len(args) > 0:
    #     INFERENCE = True

if __name__ == "__main__" and (USE_EXISTING):
    try:
        with open("model.pkl", "rb") as f:
            epochs_done, embedding_dim, hidden_dim, english_words, old_english_words, english_embeddings, old_english_embeddings, u, w, b, u_decoder, w_decoder, b_decoder, v, c = pickle.load(f)
        with open("data.pkl", "rb") as f:
            training_data, val_data, test_data = pickle.load(f)
    except:
        USE_EXISTING = False

if __name__ == "__main__" and not (USE_EXISTING):

    epochs_done = 0

    random.shuffle(p)

    num_sentence_pairs = len(p)

    # Split the dataset into Training, Validation and Test
    training_size = math.floor(num_sentence_pairs*0.8)
    val_size = math.floor(num_sentence_pairs*0.1)
    test_size = num_sentence_pairs - training_size - val_size

    training_data = p[:training_size]
    val_data = p[training_size:training_size + val_size]
    test_data = p[training_size + val_size:]

    
    # Build encoder
    all_words = list(X.keys())

    vocab_size_english = X['<COUNTS>'][1]
    vocab_size_old_english = X['<COUNTS>'][2]

    # print("vocab size english: "+str(vocab_size_english))
    # print("vocab size old english: "+str(vocab_size_old_english))

    # In case if needed to obtain the words, seperates the words in each vocabulary
    english_words = [None] * (vocab_size_english)
    old_english_words = [None] * (vocab_size_old_english)
    for word in all_words:
        if word == '<COUNTS>':
            continue
        if X[word][1] != -1:
            english_words[X[word][1]] = word
        if X[word][2] != -1:
            old_english_words[X[word][2]] = word

    # TODO May need to experiment with these?
    embedding_dim = 16
    hidden_dim = 32

    # Initialize embeddings randomly to be learned later
    english_embeddings = torch.randn(
        vocab_size_english,
        embedding_dim
    ) * 0.01
    old_english_embeddings = torch.randn(
        vocab_size_old_english,
        embedding_dim
    ) * 0.01

    # Initialize weights and bias to be trained
    u = torch.randn(
        embedding_dim,
        hidden_dim
    ) * 0.01

    w = torch.randn(
        hidden_dim,
        hidden_dim
    ) * 0.01

    b = torch.zeros(hidden_dim)

    # Initialize weights and bias randomly, need to be trained
    u_decoder = torch.randn(
        embedding_dim + hidden_dim,
        hidden_dim
    ) * 0.01
    w_decoder = torch.randn(
        hidden_dim,
        hidden_dim
    ) * 0.01
    b_decoder = torch.zeros(hidden_dim)

    v = torch.randn(
        hidden_dim,
        vocab_size_old_english
    )
    c = torch.zeros(vocab_size_old_english)

def embedding_retrieval(word_id, language):
    """
    word_id - index of the word in its language
    language - 0 for English, 1 for Old English
    """
    if language == 0:
        return english_embeddings[word_id]
    return old_english_embeddings[word_id]

def encoder(sentence):
    """Vanilla tanh RNN. Returns all hidden states and the latest one.

    Arguments:
        sentence -- List of tokens representing an English sentence
    """
    hs = []
    h = torch.zeros(hidden_dim)

    for word in sentence:
        if type(word) != int:
            word_index = word[1]
        else:
            word_index = word
        # Get its embedding
        word_embedding = embedding_retrieval(word_index, 0)
      
        z = word_embedding @ u + h @ w + b
        h = torch.tanh(z)
        hs.append(h)
    result = torch.stack(hs)
    return result, result[-1]


# Attention section:
def attention(Q, K, V):
    """Scaled dot-product attention. Returns the context vector C.

    Arguments:
        Q    -- Decoder hidden state
        K    -- Encoder outputs, pass in the hidden states obtained during the encoding
        V    -- Encoder outputs, pass in the hidden states obtained during the encoding
    Returns:
        C -- context vector
    """
    s = (Q @ K.T)/math.sqrt(Q.shape[-1])
    A = torch.softmax(s, dim=-1)
    C = A @ V
    return C


# Decoder section

# Decoder can start from the last hidden state

def decoder_prediction(hidden, encoder_hiddens, prev_embedding):
    """
    Performs decoder steps to get the next hidden state,
    and the predicted word

    TODO if have time call it from the decoder function
    """
    context = attention(
        hidden,
        encoder_hiddens,
        encoder_hiddens
    )
    x_decoder = torch.cat([prev_embedding, context])
    hidden = torch.tanh(
        x_decoder @ u_decoder + hidden @ w_decoder + b_decoder
    )
    z = hidden @ v + c
    return z, hidden


def decoder(last_encoder_hidden, encoder_hiddens):
    """
    Generation of the sentence and tokens
    """

    # Start from <SOS>
    prev_embedding = embedding_retrieval(0, 1)
    hidden = last_encoder_hidden

    result = []

    for _ in range(60):

        # Attention calculation
        context = attention(
            hidden,
            encoder_hiddens,
            encoder_hiddens
        )

        x_decoder = torch.cat([prev_embedding, context])

        hidden = torch.tanh(
           x_decoder @ u_decoder + hidden @ w_decoder + b_decoder
        )

        z = hidden @ v + c
        word_index = torch.argmax(z).item()

        # Need to get the word
        word_to_use = old_english_words[word_index]
        result.append(word_to_use)
        if word_to_use == "<EOS>":
            break
        prev_embedding = embedding_retrieval(word_index, 1)
    return result

epochs_to_do = 10

def iteration(pair):
    eng_sentence, old_eng_sentence = pair
    
    hiddens, last_hidden = encoder(eng_sentence)

    # Decoder step
    losses = []

    # starting embedding is for <SOS>
    prev_embedding = embedding_retrieval(0, 1)
    prev_word = '<SOS>'

    for i in range(len(old_eng_sentence)):
        # i will be the current index of the word
        # we will use i+1 to obtain information about the next word for teacher forcing
        
        logits, last_hidden = decoder_prediction(last_hidden, hiddens, prev_embedding)

        # Getting the word for ease of use
        
        # ensure we are not already at the expected <EOS>
        if prev_word != '<EOS>':
            next_word_value = old_eng_sentence[i+1]
            if type(next_word_value) != int:
                index = next_word_value[2]
            else:
                index = next_word_value
            # Teacher forcing to set the next token to the next actual
            # word in the sentence
            prev_embedding = embedding_retrieval(index, 1)
            prev_word = old_english_words[index]

            # Next, add up for the loss
            # losses.append(logits[index])
            losses.append(-logits.log_softmax(dim=0)[index])
    return losses

# TODO Batch collecting if we have time?
# Train model
def training():
    params = [english_embeddings, old_english_embeddings, u, w, b, u_decoder, w_decoder, b_decoder, v, c]
    for p in params:
        p.requires_grad_(True)
    optimizer = torch.optim.Adam(params, lr=0.002)
    for epoch in range(epochs_to_do):
        total_train_loss = 0.0
        best_loss = 999
        best_pairs = []
        translations = []
        for pair in training_data:
            losses = iteration(pair)

            # Calculate the cross-entropy loss
            optimizer.zero_grad()
            # losses_tensor = torch.stack(losses)
            # logp = torch.log_softmax(losses_tensor, dim=0)
            # loss = -logp.mean()
            loss = torch.stack(losses).mean()
            total_train_loss += (float(loss))
            if (FIND_EXACT_MATCHS or (GIVE_EXAMPLE and float(loss) <= (best_loss+0.01))):
                eng_sentence, old_eng_sentence = pair
                encoder_hiddens, last_encoder_hidden = encoder(eng_sentence)
                translation = decoder(last_encoder_hidden, encoder_hiddens)

            if (GIVE_EXAMPLE and float(loss) <= (best_loss+0.01)):
                if (float(loss) < best_loss-0.01):
                    best_pairs.clear()
                    translations.clear()
                best_loss = min(float(loss), best_loss)
                best_pairs.append(pair)
                translations.append(translation)
            if (FIND_EXACT_MATCHS):
                old_eng_text = []
                for token in old_eng_sentence[1:-1]:
                    old_eng_text.append(old_english_words[token[2]])
                if old_eng_text == translation[:-1]:
                    english_text = []
                    for token in eng_sentence[1:-1]:
                        english_text.append(english_words[token[1]])
                    old_eng_text = []
                    for token in old_eng_sentence[1:-1]:
                        old_eng_text.append(old_english_words[token[2]])
                    print("English input sentence: "+str(english_text))
                    print("Old English output (predicted): "+str(translation[:-1]))
                    print("Old English output (ground truth): "+str(old_eng_text))

            loss.backward()
            optimizer.step()
        
        mean_train_loss = total_train_loss / len(training_data)
        print("Epoch " + str(epochs_done + epoch + 1)+ " mean cross entropy training loss " + str(mean_train_loss))
        if GIVE_EXAMPLE:
            print("Best examples in training set with loss around "+str(best_loss) +":")
            for i in range(len(best_pairs)):
                eng_sentence, old_eng_sentence = best_pairs[i]
                english_text = []
                for token in eng_sentence[1:-1]:
                    english_text.append(english_words[token[1]])
                old_eng_text = []
                for token in old_eng_sentence[1:-1]:
                    old_eng_text.append(old_english_words[token[2]])
                print("English input sentence: "+str(english_text))
                print("Old English output (predicted): "+str(translations[i][:-1]))
                print("Old English output (ground truth): "+str(old_eng_text))
        
        if (REPORT_VALID_AND_TEST):
            total_val_loss = 0.0
            best_loss = 999
            best_pairs = []
            translations = []
            for pair in val_data:
                losses = iteration(pair)
                loss = torch.stack(losses).mean()
                total_val_loss += (float(loss))
                if (GIVE_EXAMPLE and float(loss) <= (best_loss+0.01)):
                    eng_sentence, old_eng_sentence = pair
                    encoder_hiddens, last_encoder_hidden = encoder(eng_sentence)
                    translation = decoder(last_encoder_hidden, encoder_hiddens)
                    if (float(loss) < best_loss-0.01):
                        best_pairs.clear()
                        translations.clear()
                    best_loss = min(float(loss), best_loss)
                    best_pairs.append(pair)
                    translations.append(translation)
            if GIVE_EXAMPLE:
                print("Best examples in valid set with loss around "+str(best_loss) +":")
                for i in range(len(best_pairs)):
                    eng_sentence, old_eng_sentence = best_pairs[i]
                    english_text = []
                    for token in eng_sentence[1:-1]:
                        english_text.append(english_words[token[1]])
                    old_eng_text = []
                    for token in old_eng_sentence[1:-1]:
                        old_eng_text.append(old_english_words[token[2]])
                    print("English input sentence: "+str(english_text))
                    print("Old English output (predicted): "+str(translations[i][:-1]))
                    print("Old English output (ground truth): "+str(old_eng_text))
            total_test_loss = 0.0
            best_loss = 999
            best_pairs = []
            translations = []
            for pair in test_data:
                losses = iteration(pair)
                loss = torch.stack(losses).mean()
                total_test_loss += (float(loss))
                if (GIVE_EXAMPLE and float(loss) <= (best_loss+0.01)):
                    eng_sentence, old_eng_sentence = pair
                    encoder_hiddens, last_encoder_hidden = encoder(eng_sentence)
                    translation = decoder(last_encoder_hidden, encoder_hiddens)
                    if (float(loss) < best_loss-0.01):
                        best_pairs.clear()
                        translations.clear()
                    best_loss = min(float(loss), best_loss)
                    best_pairs.append(pair)
                    translations.append(translation)
            if GIVE_EXAMPLE:
                print("Best examples in test set with loss around "+str(best_loss) +":")
                for i in range(len(best_pairs)):
                    eng_sentence, old_eng_sentence = best_pairs[i]
                    english_text = []
                    for token in eng_sentence[1:-1]:
                        english_text.append(english_words[token[1]])
                    old_eng_text = []
                    for token in old_eng_sentence[1:-1]:
                        old_eng_text.append(old_english_words[token[2]])
                    print("English input sentence: "+str(english_text))
                    print("Old English output (predicted): "+str(translations[i][:-1]))
                    print("Old English output (ground truth): "+str(old_eng_text))
            mean_val_loss = total_val_loss / len(val_data)
            mean_test_loss = total_test_loss / len(test_data)
            print("Epoch " + str(epochs_done + epoch + 1)+ " mean cross entropy validation loss " + str(mean_val_loss))
            print("Epoch " + str(epochs_done + epoch + 1)+ " mean cross entropy test loss " + str(mean_test_loss))

if __name__ == "__main__" and not INFERENCE:

    training()

    with open("model.pkl", "wb") as f:
        pickle.dump((epochs_done + epochs_to_do, embedding_dim, hidden_dim, english_words, old_english_words, english_embeddings, old_english_embeddings, u, w, b, u_decoder, w_decoder, b_decoder, v, c), f)
    with open("data.pkl", "wb") as f:
        pickle.dump((training_data, val_data, test_data), f)

if __name__ == "__main__":
    # Example sentence to do inference on
    input = "good morning glory"
    args = sys.argv[1:]
    if len(args) > 0:
        input = " ".join(args).lower()

    print("Input sentence: "+input)

    # Convert to index form
    input_as_indices = [0]
    for word in input.split():
        # Find the word in the vocabulary
        if word in english_words:
            # For now skipping unknown words
            input_as_indices.append(X[word])
    input_as_indices.append(1)

    encoder_hiddens, last_encoder_hidden = encoder(input_as_indices)
    translation = decoder(last_encoder_hidden, encoder_hiddens)

    print(translation)
    print("Output sentence: "+" ".join(translation[:-1]))
