# CSC413-Final-Project

Introduction to the deep learning model we're building
Model: - figure/diagram of the model architecture that demonstrates understanding of the steps involved in computing the forward pass - Count the number of parameters in the model, and a description of where the parameters come from - Examples of how the model performs on two actual examples from the test set: one successful and one unsuccessful

Model Architecture for RNN with attention, English to Old English translator:
![English to Old English RNN with attention translator](ModelArchitecture.jpg)

Hyperparameters:

    embedding_dim = 16
    hidden_dim = 32
    vocab_size_english = 8740
    vocab_size_old_english = 13774

Parameter sizes:

    english_embeddings = vocab_size_english * embedding_dim
    old_english_embeddings = vocab_size_old_english * embedding_dim

    u = embedding_dim * hidden_dim

    w = hidden_dim * hidden_dim

    b = hidden_dim

    u_decoder = (embedding_dim + hidden_dim) * hidden_dim
    w_decoder = hidden_dim * hidden_dim
    b_decoder = hidden_dim

    v = hidden_dim * vocab_size_old_english
    c = vocab_size_old_english

total number of parameters:

    (vocab_size_english * embedding_dim) + (vocab_size_old_english * embedding_dim) + (embedding_dim * hidden_dim) + ((embedding_dim + hidden_dim) * hidden_dim) + 2 * (hidden_dim^2) + 2 * (hidden_dim) + (hidden_dim * vocab_size_old_english) + vocab_size_old_english

evaulated:

    (8740 * 16) + (13774 * 16) + (16 * 32) + ((16 + 32) * 32) + 2 * (32^2) + 2 * (32) + (32 * 13774) + 13774 = 818926

The total number of parameters in the model is 818926

A test set example of a partially successful translation:

    English input sentence: ['hrothgar', 'gave', 'reply', 'the', 'helmet', 'of', 'the', 'scyldings']
    Old English output (predicted): ['hroðgar', 'maþelode', 'and', 'fah', 'warað', 'rodera', 'wita', 'ond', 'forþon', 'nis', 'nu', 'hafað', 'fæder', 'mid', 'frean', 'eac']
    Old English output (ground truth): ['hroðgar', 'maþelode', 'helm', 'scyldinga']

A test set example of a failed translation:

    English input sentence: ['let', 'us', 'go', 'into', 'the', 'forest', 'into', 'the', 'shelter', 'of', 'this', 'wood']
    Old English output (predicted): ['forþon', 'ic', 'engel', 'feor', 'ac', 'ic', 'on', 'þam', 'burgwarum', 'nægla', 'ymbutan', 'on', 'þritig', 'wintergerimes', 'weoruld', 'hyldo', 'ge', 'on', 'þyssum', 'willum', 'þæs', 'gehyran', 'habbað', 'we', 'me', 'an', 'ne', 'magun', 'willan', 'in', 'godcundum', 'secga', 'dæda']
    Old English output (ground truth): ['uton', 'gan', 'on', 'þysne', 'weald', 'innan', 'on', 'þisses', 'holtes', 'hleo']

Data: - Describe the source of your data - Provide summary statistics of your data to help interpret your results (similar to in the proposal) - Describe how you transformed the data (e.g. any data augmentation techniques) - If appropriate to your project, describe how the train/validation/test set was split. (Note that splitting the training/validation/test set is not always straightforward!)

. The training/valid/test sets were split 80\%/10\%/10\% randomly from all of the sentence pairs.

Training: - The training curve of your final model - A description how you tuned hyper-parameters

Training curve: 
![Model Loss Over 30 Epochs of Training](Model-Loss-Over-30-Epochs-of-Training.png)

Results: - Describe the quantitative measure that you are using to evaluate your result - Describe the quantitative and qualitative results - A justification that your implemented method performed reasonably, given the difficulty of the problem—or a hypothesis for why it doesn’t (this is extremely important)

Ethical Consideration: - Description of a use of the system that could give rise to ethical issues. Are there limitations of your model? Your training data?

When considering potential ethical issues that could result from the use of this model, there is the potential for malicious use with concealing information and making believable fake information. With concealing information, this ties into how censorship is handled in online settings, with certain phrases and words not being allowed to be used. Often, people who wish to bypass such censorship resort to exploring its limitations and trying different combinations of characters or words in an attempt to find unhandled edge cases that would allow them to convey the prohibited message. It is likely that many such implementations expect to only deal with English or other modern languages so the use of old English may be able to bypass some restrictions. Additionally, having something that can be considered unexpected behaviour can be used as a tool for figuring out how these systems works. Users can try various combinations with characters and old English words in an attempt to deduce how it works and in rare cases how it can be exploited. Another problem that can arise is the generation of old English to serve a harmful purpose. One such situation could be the use of old English as a scamming tool. Many scamming stories involve people willing to believe anything that a scammer tells them. With the ability to generate Old English text, they can make their stories and claims more believable. For example, if they wanted to make claims about being part of some powerful family with great religious importance, they could generate Old English text to back up their claims.

Authors

- A description of how the work was split—i.e. who did what in this project.
