"""Fixed PT-BR stopword list for the topic classifier (no download needed).

Based on the usual Portuguese function words (articles, prepositions,
pronouns, conjunctions, forms of ser/estar/ter/haver) plus the question
fillers that appear in every topic ("como", "qual", "posso", "devo", ...),
which otherwise dominate the word features. Lowercase, with accents, to match
`TfidfVectorizer`'s default preprocessing. Single-letter words are left out:
the default token pattern already ignores them.
"""

PT_STOPWORDS: frozenset[str] = frozenset(
    """
    ao aos as às da das de do dos em na nas no nos num numa numas nuns um uma umas uns
    para pra por pelo pela pelos pelas com sem sob sobre entre até após ante contra desde
    perante dentro fora através
    que se não sim mas ou nem também já só ainda mais menos muito muitos muita muitas
    pouco pouca poucos poucas bem mal então porque porquê pois logo assim como quando
    onde aonde enquanto embora caso quanto quanta quantos quantas qual quais quem cujo
    cuja cujos cujas
    eu tu ele ela nós vós eles elas você vocês me te lhe lhes nos vos se si mim ti
    comigo contigo conosco consigo
    meu minha meus minhas teu tua teus tuas seu sua seus suas nosso nossa nossos nossas
    dele dela deles delas
    este esta estes estas esse essa esses essas aquele aquela aqueles aquelas isto isso
    aquilo neste nesta nestes nestas nesse nessa nesses nessas naquele naquela naqueles
    naquelas disto disso daquilo deste desta destes destas desse dessa desses dessas
    daquele daquela daqueles daquelas
    outro outra outros outras mesmo mesma mesmos mesmas todo toda todos todas tudo nada
    algo alguém algum alguma alguns algumas nenhum nenhuma cada qualquer quaisquer vários
    várias tal tais
    é ser sou somos são era eram foi foram fosse fossem seja sejam será serão seria seriam
    sendo sido
    estar estou está estamos estão estava estavam esteve estiveram esteja estejam estando
    ter tenho tem temos têm tinha tinham teve tiveram tenha tenham terá teria tendo tido
    haver há havia houve haja haverá
    fazer faço faz fazem fiz feito
    posso pode podem podemos poderia poderiam poder
    devo deve devem devemos deveria deveriam
    preciso precisa precisam
    consegue conseguem
    quero quer querem
    existe existem possível forma formas maneira maneiras jeito
    """.split()
)
