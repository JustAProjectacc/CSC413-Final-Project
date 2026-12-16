# CSC413-Final-Project

An encoder-decoder RNN with attention model that aims to translate English sentences into Old English. 

Running the scripts:

Run the scripts on Python 3 with all of the approiate packages installed.

Run "python3 tokenization.py" the dataset the_old_english_dataset.csv in the directory to get vocab_and_pairs.pkl

Run "python3 procedure.py" to start training and/or doing inference. There are various variables in procedure.py you can change to determine how many epoch you want to train, whether to use an existing model or to start a new one, what losses you want it to output, weather you want individual examples, etc. After training it will output data.pkl and model.pkl.

You can put in arguments for procecdure.py to get it to do translation on a custom sentence, remember to set INFERENCE=True in the file if you want to do inference only. For example the sentence "python3 procedure.py Amen Matthew" will get it to attempt to translate that sentence. 

Model: 

Model Architecture for RNN with attention, English to Old English translator:
![English to Old English RNN with attention translator](ModelArchitecture.jpg)

Hyperparameters:

    embedding_dim = 16
    hidden_dim = 32
    vocab_size_english = 8740
    vocab_size_old_english = 13774

Parameters sizes and where they come from:

    english_embeddings = vocab_size_english * embedding_dim # embedding of english words 
    old_english_embeddings = vocab_size_old_english * embedding_dim # embedding of old english words

    u = embedding_dim * hidden_dim # encoder input-to-hidden weights
    w = hidden_dim * hidden_dim # encoder hidden-to-hidden weights
    b = hidden_dim # encoder hidden layer biases

    u_decoder = (embedding_dim + hidden_dim) * hidden_dim # decoder input-to-hidden weights
    w_decoder = hidden_dim * hidden_dim # decoder hidden-to-hidden weights
    b_decoder = hidden_dim  # decoder hidden layer biases

    v = hidden_dim * vocab_size_old_english # decoder output weights 
    c = vocab_size_old_english # decoder output biases 

total number of parameters:

    (vocab_size_english * embedding_dim) + (vocab_size_old_english * embedding_dim) + (embedding_dim * hidden_dim) + ((embedding_dim + hidden_dim) * hidden_dim) + 2 * (hidden_dim^2) + 2 * (hidden_dim) + (hidden_dim * vocab_size_old_english) + vocab_size_old_english

evaulated:

    (8740 * 16) + (13774 * 16) + (16 * 32) + ((16 + 32) * 32) + 2 * (32^2) + 2 * (32) + (32 * 13774) + 13774 = 818926

The total number of parameters in the model is 818926. 

A test set example of a partially successful translation:

    English input sentence: ['hrothgar', 'gave', 'reply', 'the', 'helmet', 'of', 'the', 'scyldings']
    Old English output (predicted): ['hroðgar', 'maþelode', 'and', 'fah', 'warað', 'rodera', 'wita', 'ond', 'forþon', 'nis', 'nu', 'hafað', 'fæder', 'mid', 'frean', 'eac']
    Old English output (ground truth): ['hroðgar', 'maþelode', 'helm', 'scyldinga']

A test set example of a failed translation:

    English input sentence: ['let', 'us', 'go', 'into', 'the', 'forest', 'into', 'the', 'shelter', 'of', 'this', 'wood']
    Old English output (predicted): ['forþon', 'ic', 'engel', 'feor', 'ac', 'ic', 'on', 'þam', 'burgwarum', 'nægla', 'ymbutan', 'on', 'þritig', 'wintergerimes', 'weoruld', 'hyldo', 'ge', 'on', 'þyssum', 'willum', 'þæs', 'gehyran', 'habbað', 'we', 'me', 'an', 'ne', 'magun', 'willan', 'in', 'godcundum', 'secga', 'dæda']
    Old English output (ground truth): ['uton', 'gan', 'on', 'þysne', 'weald', 'innan', 'on', 'þisses', 'holtes', 'hleo']

Data:

Our data comes from https://www.kaggle.com/datasets/alejopaullier/the-old-english-texts/data and we downloaded it as a CSV file and put it into this directory before processing it with tokenization.py. The original CSV file had supposedly 26,000 sentence pairs across around 2,210 paragraph pairs, while we only extracted 3,910 useable sentence pairs with tokenization.py. We used regex to split each paragraph indivudally into sentences, and we discarded any paragraphs which have different number of sentences in an attempt to avoid mismatches. All of the text was converted to lowercase and special characters were generally discarded so that sentences became an array of lowercase words with no punctuation. The training/valid/test sets were split 80\%/10\%/10\% randomly from all of the sentence pairs. 

Training: 

Training curve: 
![Model Loss Over 30 Epochs of Training](Model-Loss-Over-30-Epochs-of-Training.png)

We tried tuning hyperparameters for  up and down to minize valid loss but they do not seem to bring it down and the pattern is that valid trends upwards as the model trends more, so we just set them at 16 and 32 which was enough for the model to at least memorize training data while not being too slow to train. Though initally we did set the learning rate too high at 0.05 which caused the model's training loss to increase over time, so we set it lower at 0.002 which meant that the model learnt at a reasonable pace while the training loss still trended lower over time.

Results:

We used mean cross entropy loss to quantitatively measure our result because that was what we used for gradient descent on the model. Although training loss reached a somewhat reasonable (but not good) amount of 2, valid and test loss went up to over 12 after 30 epochs of training. Qualitative some of the training output were an exact match to the ground truth:

    English input sentence: ['then', 'came', 'the', 'morning-shine', 'brightest', 'of', 'beacons', 'over', 'the', 'water', 'holy', 'from', 'the', 'gloaming']
    Old English output (predicted): ['þa', 'com', 'morgentorht', 'beacna', 'beorhtost', 'ofer', 'breomo', 'sneowan', 'halig', 'of', 'heolstre']
    Old English output (ground truth): ['þa', 'com', 'morgentorht', 'beacna', 'beorhtost', 'ofer', 'breomo', 'sneowan', 'halig', 'of', 'heolstre']

However when it came to the valid and test sets none of the results were impressive and it was very wrong most of the time and even "good" results were bad:

    English input sentence: ['hrothgar', 'gave', 'reply', 'the', 'helmet', 'of', 'the', 'scyldings']
    Old English output (predicted): ['hroðgar', 'maþelode', 'and', 'fah', 'warað', 'rodera', 'wita', 'ond', 'forþon', 'nis', 'nu', 'hafað', 'fæder', 'mid', 'frean', 'eac']
    Old English output (ground truth): ['hroðgar', 'maþelode', 'helm', 'scyldinga']

The model only successfully translated the first 3 English words "hrothgar gave reply" into their Old English counterparts "hroðgar maþelode" before outputing nonsense. 

The leading hypothesis for why the model performed so poorly regardless of hyperparameters was the sparsity of training data, as around 3900 sentence pairs (many of them incorrect) is not generally enough for a model to do general translation. Successful examples of even simple translation models had hundreds of thousands and even millions of sentence pairs, so it seems clear that 3900 sentence pairs was nearly enough for a model to memorize the underlying complexity when it comes to language translation. 

Ethical Consideration:

When considering potential ethical issues that could result from the use of this model, there is the potential for malicious use with concealing information and making believable fake information. With concealing information, this ties into how censorship is handled in online settings, with certain phrases and words not being allowed to be used. Often, people who wish to bypass such censorship resort to exploring its limitations and trying different combinations of characters or words in an attempt to find unhandled edge cases that would allow them to convey the prohibited message. It is likely that many such implementations expect to only deal with English or other modern languages so the use of old English may be able to bypass some restrictions. Additionally, having something that can be considered unexpected behaviour can be used as a tool for figuring out how these systems works. Users can try various combinations with characters and old English words in an attempt to deduce how it works and in rare cases how it can be exploited. Another problem that can arise is the generation of old English to serve a harmful purpose. One such situation could be the use of old English as a scamming tool. Many scamming stories involve people willing to believe anything that a scammer tells them. With the ability to generate Old English text, they can make their stories and claims more believable. For example, if they wanted to make claims about being part of some powerful family with great religious importance, they could generate Old English text to back up their claims.

Authors:
- Justin Tran: final report (most of the writing), dataset selection, first version of procedure.py, model architecture figure, Ethical Consideration portion of this README, 
- Mingze Li: final report (some of the writing), tokenization.py, debugging and improving procedure.py, model training and tuning, model loss graph, most of this README
