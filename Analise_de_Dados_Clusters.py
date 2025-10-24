import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import re
import warnings
warnings.filterwarnings('ignore')

# ============================  
# FUNÇÕES AUXILIARES
# ============================

def ler_arquivo(fasta_path):
    """Lê arquivo FASTA e retorna cabeçalhos, sequências e classes."""
    sequencias, cabecalhos, classes = [], [], []
    try:
        with open(fasta_path, 'r') as arquivo:
            sequencia_atual, cabecalho_atual = "", ""
            for linha in arquivo:
                linha = linha.strip()
                if linha.startswith('>'):
                    if cabecalho_atual and sequencia_atual:
                        cabecalhos.append(cabecalho_atual)
                        sequencias.append(sequencia_atual)
                        match = re.search(r'a\.\d+\.\d+\.\d+', cabecalho_atual)
                        classes.append(match.group() if match else 'desconhecida')
                    cabecalho_atual = linha
                    sequencia_atual = ""
                elif linha:
                    sequencia_atual += linha
            if cabecalho_atual and sequencia_atual:
                cabecalhos.append(cabecalho_atual)
                sequencias.append(sequencia_atual)
                match = re.search(r'a\.\d+\.\d+\.\d+', cabecalho_atual)
                classes.append(match.group() if match else 'desconhecida')
        print(f"✅ {len(sequencias)} sequências carregadas de {fasta_path}")
        return cabecalhos, sequencias, classes
    except FileNotFoundError:
        print(f"❌ Arquivo {fasta_path} não encontrado.")
        return [], [], []


def estatisticas_basicas(sequencias, classes):
    tamanhos = [len(seq) for seq in sequencias]
    print("\n=== ESTATÍSTICAS BÁSICAS ===")
    print(f"📏 Total de sequências: {len(sequencias)}")
    print(f"🔹 Tamanho mínimo: {min(tamanhos)}")
    print(f"🔹 Tamanho máximo: {max(tamanhos)}")
    print(f"🔹 Tamanho médio: {sum(tamanhos)/len(tamanhos):.1f}")
    print(f"🔹 Classes distintas: {len(set(classes))}")

    contador = Counter(classes)
    print("\n📊 Top 10 classes mais comuns:")
    for classe, qtd in contador.most_common(10):
        print(f"   {classe}: {qtd}")


def composicao_aminoacidos(sequencias):
    """Conta frequência de cada aminoácido."""
    print("\n=== COMPOSIÇÃO DE AMINOÁCIDOS ===")
    todos = "".join(sequencias).upper()
    contador = Counter(todos)
    total = sum(contador.values())
    for aa, count in sorted(contador.items()):
        print(f"{aa}: {count} ({(count/total)*100:.2f}%)")
    sns.barplot(x=list(contador.keys()), y=list(contador.values()), palette="viridis")
    plt.title("Frequência de Aminoácidos nas Sequências")
    plt.xlabel("Aminoácido")
    plt.ylabel("Frequência")
    plt.show()


def buscar_por_organismo(cabecalhos):
    termo = input("Digite parte do nome do organismo: ").lower()
    encontrados = [h for h in cabecalhos if termo in h.lower()]
    print(f"\n🔍 {len(encontrados)} sequências encontradas com '{termo}':")
    for h in encontrados[:10]:
        print(" ", h)
    if len(encontrados) > 10:
        print("   ... (mostrando apenas 10)")


def comparar_arquivos(arquivo1, arquivo2):
    """Compara IDs de proteínas entre dois arquivos FASTA."""
    c1, s1, _ = ler_arquivo(arquivo1)
    c2, s2, _ = ler_arquivo(arquivo2)
    ids1 = set([re.search(r'[a-zA-Z0-9_]+', h).group() for h in c1])
    ids2 = set([re.search(r'[a-zA-Z0-9_]+', h).group() for h in c2])
    inter = ids1 & ids2
    print("\n=== COMPARAÇÃO ENTRE ARQUIVOS ===")
    print(f"Arquivo 1: {len(ids1)} proteínas")
    print(f"Arquivo 2: {len(ids2)} proteínas")
    print(f"Em comum: {len(inter)} proteínas")
    if inter:
        print("Exemplos:", list(inter)[:5])


# ============================
# CLUSTERING PRINCIPAL
# ============================

def executar_clustering(sequencias, classes):
    print("\n=== INICIANDO CLUSTERING ===")
    aminoacidos = 'ACDEFGHIKLMNPQRSTVWY'

    # Gera pares 2x2
    todos_os_pares_2x2 = [f"{a1}{a2}X{a3}{a4}"
        for a1 in aminoacidos for a2 in aminoacidos for a3 in aminoacidos for a4 in aminoacidos]
    par_para_indice = {p: i for i, p in enumerate(todos_os_pares_2x2)}

    def extrair_pares_2x2(sequencia, skip=2):
        pares = []
        for i in range(len(sequencia) - (2 + skip + 1)):
            parte1 = sequencia[i:i+2]
            parte2 = sequencia[i+skip:i+skip+2]
            if len(parte1) == 2 and len(parte2) == 2:
                pares.append(f"{parte1}X{parte2}")
        return pares

    num_seq = min(400, len(sequencias))
    matriz = np.zeros((num_seq, len(todos_os_pares_2x2)), dtype=int)
    for i in range(num_seq):
        pares = set(extrair_pares_2x2(sequencias[i].upper()))
        for p in pares:
            if p in par_para_indice:
                matriz[i, par_para_indice[p]] = 1

    variancias = np.var(matriz, axis=0)
    matriz = matriz[:, variancias > 0]
    dados = StandardScaler().fit_transform(matriz)
    pca = PCA(n_components=min(50, matriz.shape[1], num_seq-1))
    dados_pca = pca.fit_transform(dados)

    print(f"PCA reduzido para {dados_pca.shape[1]} componentes.")
    kmeans = KMeans(n_clusters=5, random_state=42, n_init=20)
    rotulos = kmeans.fit_predict(dados_pca)
    score = silhouette_score(dados_pca, rotulos)
    print(f"✅ KMeans executado com sucesso. Silhouette Score = {score:.4f}")

    plt.figure(figsize=(8,6))
    plt.scatter(dados_pca[:,0], dados_pca[:,1], c=rotulos, cmap='tab20', alpha=0.7)
    plt.title("Clusters K-Means (PCA)")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.show()


# ============================
# DASHBOARD GERAL
# ============================

def dashboard_geral(sequencias, classes):
    """Cria painéis visuais com várias estatísticas gerais."""
    print("\n=== GERANDO DASHBOARD GERAL ===")
    tamanhos = [len(seq) for seq in sequencias]
    aminoacidos = "".join(sequencias).upper()
    contagem_aa = Counter(aminoacidos)
    contagem_classes = Counter(classes)

    plt.figure(figsize=(18, 10))
    
    # 1. Distribuição dos tamanhos das sequências
    plt.subplot(2, 2, 1)
    sns.histplot(tamanhos, bins=20, kde=True, color="steelblue")
    plt.title("Distribuição dos Tamanhos das Sequências")
    plt.xlabel("Comprimento (aa)")
    plt.ylabel("Frequência")

    # 2. Top 10 classes SCOP
    plt.subplot(2, 2, 2)
    top_classes = dict(contagem_classes.most_common(10))
    sns.barplot(x=list(top_classes.keys()), y=list(top_classes.values()), palette="viridis")
    plt.title("Top 10 Classes SCOP")
    plt.xlabel("Classe")
    plt.ylabel("Quantidade")
    plt.xticks(rotation=45)

    # 3. Frequência de aminoácidos
    plt.subplot(2, 2, 3)
    sns.barplot(x=list(contagem_aa.keys()), y=list(contagem_aa.values()), palette="magma")
    plt.title("Composição de Aminoácidos")
    plt.xlabel("Aminoácido")
    plt.ylabel("Frequência")

    # 4. PCA rápido de composição de aminoácidos por sequência
    plt.subplot(2, 2, 4)
    aa = 'ACDEFGHIKLMNPQRSTVWY'
    vetor = np.array([[seq.count(a) for a in aa] for seq in sequencias])
    pca = PCA(n_components=2)
    coords = pca.fit_transform(vetor)
    plt.scatter(coords[:, 0], coords[:, 1], alpha=0.6, color='teal')
    plt.title("PCA de Composição de Aminoácidos")
    plt.xlabel("PC1")
    plt.ylabel("PC2")

    plt.tight_layout()
    plt.show()
    print("📊 Dashboard geral exibido com sucesso.")


# ============================
# MENU PRINCIPAL
# ============================

def menu():
    cabecalhos, sequencias, classes = [], [], []
    arquivo_carregado = None

    while True:
        print("\n=== MENU PRINCIPAL ===")
        print("1. Carregar arquivo FASTA")
        print("2. Ver estatísticas básicas")
        print("3. Ver composição de aminoácidos")
        print("4. Buscar por organismo")
        print("5. Comparar dois arquivos FASTA")
        print("6. Executar clustering completo")
        print("7. Gerar dashboard geral")
        print("0. Sair")

        opcao = input("Escolha uma opção: ").strip()

        if opcao == '1':
            caminho = input("Digite o nome do arquivo FASTA (ex: arquivo1.txt): ").strip()
            cabecalhos, sequencias, classes = ler_arquivo(caminho)
            arquivo_carregado = caminho
        elif opcao == '2':
            if not sequencias:
                print("❌ Nenhum arquivo carregado ainda.")
            else:
                estatisticas_basicas(sequencias, classes)
        elif opcao == '3':
            if not sequencias:
                print("❌ Nenhum arquivo carregado ainda.")
            else:
                composicao_aminoacidos(sequencias)
        elif opcao == '4':
            if not cabecalhos:
                print("❌ Nenhum arquivo carregado ainda.")
            else:
                buscar_por_organismo(cabecalhos)
        elif opcao == '5':
            a1 = input("Digite o nome do primeiro arquivo: ").strip()
            a2 = input("Digite o nome do segundo arquivo: ").strip()
            comparar_arquivos(a1, a2)
        elif opcao == '6':
            if not sequencias:
                print("❌ Nenhum arquivo carregado ainda.")
            else:
                executar_clustering(sequencias, classes)
        elif opcao == '7':
            if not sequencias:
                print("❌ Nenhum arquivo carregado ainda.")
            else:
                dashboard_geral(sequencias, classes)
        elif opcao == '0':
            print("Encerrando programa.")
            break
        else:
            print("⚠️ Opção inválida, tente novamente.")


# ============================
# INÍCIO
# ============================

if __name__ == "__main__":
    print("=== ANÁLISE COMPLETA DE PROTEÍNAS COM DASHBOARDS ===")
    menu()
