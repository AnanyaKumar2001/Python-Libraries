# Python AI/ML Import Reference

A category-wise reference for Machine Learning, NLP, Deep Learning, Computer Vision, Generative AI, RAG and MLOps.

Imports are examples, not a single executable script. Availability depends on package versions; imports have not been execution-tested.

## 1. Basic data science libraries

``` python
import numpy as np
import pandas as pd
import scipy
import math
import statistics
import random
import polars as pl
import dask.dataframe as dd
import sympy as sp
import statsmodels.api as sm
import cupy as cp
import pyarrow as pa
from collections import Counter
from collections import defaultdict
from scipy import stats
from scipy.stats import norm
from scipy.stats import zscore
from scipy.stats import pearsonr
from scipy.stats import spearmanr
from scipy.stats import chi2_contingency
from scipy.stats import ttest_ind
from scipy.stats import f_oneway
from scipy.spatial.distance import euclidean
from scipy.spatial.distance import cosine
```

## 2. Data visualization

``` python
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import missingno as msno
import altair as alt
import graphviz
from matplotlib import pyplot
from matplotlib.colors import ListedColormap
from bokeh.plotting import figure
from bokeh.plotting import show
from wordcloud import WordCloud
from pandas.plotting import scatter_matrix
from yellowbrick.classifier import ConfusionMatrix
from yellowbrick.classifier import ClassificationReport
from yellowbrick.cluster import KElbowVisualizer
from yellowbrick.cluster import SilhouetteVisualizer
```

## 3.1 Data preprocessing

``` python
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import RobustScaler
from sklearn.preprocessing import MaxAbsScaler
from sklearn.preprocessing import Normalizer
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import OrdinalEncoder
from sklearn.preprocessing import TargetEncoder
from sklearn.preprocessing import LabelBinarizer
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.preprocessing import PolynomialFeatures
from sklearn.preprocessing import Binarizer
from sklearn.preprocessing import PowerTransformer
from sklearn.preprocessing import QuantileTransformer
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.preprocessing import FunctionTransformer
from sklearn.preprocessing import SplineTransformer
from sklearn.preprocessing import add_dummy_feature
from sklearn.preprocessing import scale
from sklearn.preprocessing import normalize
from sklearn.preprocessing import binarize
from sklearn.preprocessing import minmax_scale
from sklearn.preprocessing import robust_scale
from sklearn.preprocessing import maxabs_scale
from sklearn.preprocessing import power_transform
from sklearn.preprocessing import quantile_transform
```

## 3.2 Missing values

``` python
from sklearn.impute import SimpleImputer
from sklearn.impute import KNNImputer
from sklearn.impute import MissingIndicator
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
```

## 3.3 Linear models

``` python
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import LogisticRegressionCV
from sklearn.linear_model import Ridge
from sklearn.linear_model import RidgeCV
from sklearn.linear_model import RidgeClassifier
from sklearn.linear_model import RidgeClassifierCV
from sklearn.linear_model import Lasso
from sklearn.linear_model import LassoCV
from sklearn.linear_model import LassoLars
from sklearn.linear_model import LassoLarsCV
from sklearn.linear_model import LassoLarsIC
from sklearn.linear_model import ElasticNet
from sklearn.linear_model import ElasticNetCV
from sklearn.linear_model import SGDClassifier
from sklearn.linear_model import SGDRegressor
from sklearn.linear_model import SGDOneClassSVM
from sklearn.linear_model import BayesianRidge
from sklearn.linear_model import ARDRegression
from sklearn.linear_model import HuberRegressor
from sklearn.linear_model import RANSACRegressor
from sklearn.linear_model import TheilSenRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.linear_model import GammaRegressor
from sklearn.linear_model import TweedieRegressor
from sklearn.linear_model import QuantileRegressor
from sklearn.linear_model import Perceptron
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.linear_model import PassiveAggressiveRegressor
from sklearn.linear_model import OrthogonalMatchingPursuit
from sklearn.linear_model import OrthogonalMatchingPursuitCV
from sklearn.linear_model import MultiTaskLasso
from sklearn.linear_model import MultiTaskLassoCV
from sklearn.linear_model import MultiTaskElasticNet
from sklearn.linear_model import MultiTaskElasticNetCV
from sklearn.linear_model import Lars
from sklearn.linear_model import LarsCV
```

## 3.4 Decision trees

``` python
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import DecisionTreeRegressor
from sklearn.tree import ExtraTreeClassifier
from sklearn.tree import ExtraTreeRegressor
from sklearn.tree import plot_tree
from sklearn.tree import export_graphviz
from sklearn.tree import export_text
```

## 3.5 Ensembles

``` python
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import BaggingClassifier
from sklearn.ensemble import BaggingRegressor
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import AdaBoostRegressor
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.ensemble import VotingClassifier
from sklearn.ensemble import VotingRegressor
from sklearn.ensemble import StackingClassifier
from sklearn.ensemble import StackingRegressor
from sklearn.ensemble import IsolationForest
from sklearn.ensemble import RandomTreesEmbedding
```

## 3.6 SVM

``` python
from sklearn.svm import SVC
from sklearn.svm import SVR
from sklearn.svm import LinearSVC
from sklearn.svm import LinearSVR
from sklearn.svm import NuSVC
from sklearn.svm import NuSVR
from sklearn.svm import OneClassSVM
```

## 3.7 Neighbors

``` python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neighbors import RadiusNeighborsClassifier
from sklearn.neighbors import RadiusNeighborsRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.neighbors import NearestCentroid
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neighbors import KernelDensity
from sklearn.neighbors import BallTree
from sklearn.neighbors import KDTree
from sklearn.neighbors import NeighborhoodComponentsAnalysis
from sklearn.neighbors import KNeighborsTransformer
from sklearn.neighbors import RadiusNeighborsTransformer
from sklearn.neighbors import kneighbors_graph
from sklearn.neighbors import radius_neighbors_graph
```

## 3.8 Naive Bayes

``` python
from sklearn.naive_bayes import GaussianNB
from sklearn.naive_bayes import MultinomialNB
from sklearn.naive_bayes import BernoulliNB
from sklearn.naive_bayes import ComplementNB
from sklearn.naive_bayes import CategoricalNB
```

## 3.9 Clustering

``` python
from sklearn.cluster import KMeans
from sklearn.cluster import MiniBatchKMeans
from sklearn.cluster import BisectingKMeans
from sklearn.cluster import DBSCAN
from sklearn.cluster import HDBSCAN
from sklearn.cluster import AgglomerativeClustering
from sklearn.cluster import MeanShift
from sklearn.cluster import SpectralClustering
from sklearn.cluster import AffinityPropagation
from sklearn.cluster import Birch
from sklearn.cluster import OPTICS
from sklearn.cluster import FeatureAgglomeration
from sklearn.cluster import SpectralBiclustering
from sklearn.cluster import SpectralCoclustering
from sklearn.cluster import estimate_bandwidth
from sklearn.cluster import k_means
from sklearn.cluster import dbscan
from sklearn.cluster import mean_shift
from sklearn.cluster import spectral_clustering
```

## 3.10 Mixture models

``` python
from sklearn.mixture import GaussianMixture
from sklearn.mixture import BayesianGaussianMixture
```

## 3.11 Gaussian processes

``` python
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF
from sklearn.gaussian_process.kernels import Matern
from sklearn.gaussian_process.kernels import WhiteKernel
from sklearn.gaussian_process.kernels import ConstantKernel
from sklearn.gaussian_process.kernels import DotProduct
from sklearn.gaussian_process.kernels import RationalQuadratic
from sklearn.gaussian_process.kernels import ExpSineSquared
```

## 3.12 Discriminant analysis

``` python
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
```

## 3.13 Neural networks

``` python
from sklearn.neural_network import MLPClassifier
from sklearn.neural_network import MLPRegressor
from sklearn.neural_network import BernoulliRBM
```

## 3.14 Dimensionality reduction

``` python
from sklearn.decomposition import PCA
from sklearn.decomposition import KernelPCA
from sklearn.decomposition import IncrementalPCA
from sklearn.decomposition import SparsePCA
from sklearn.decomposition import MiniBatchSparsePCA
from sklearn.decomposition import TruncatedSVD
from sklearn.decomposition import FastICA
from sklearn.decomposition import NMF
from sklearn.decomposition import MiniBatchNMF
from sklearn.decomposition import FactorAnalysis
from sklearn.decomposition import DictionaryLearning
from sklearn.decomposition import MiniBatchDictionaryLearning
from sklearn.decomposition import SparseCoder
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.manifold import TSNE
from sklearn.manifold import Isomap
from sklearn.manifold import LocallyLinearEmbedding
from sklearn.manifold import MDS
from sklearn.manifold import SpectralEmbedding
from sklearn.manifold import trustworthiness
from sklearn.random_projection import GaussianRandomProjection
from sklearn.random_projection import SparseRandomProjection
from sklearn.random_projection import johnson_lindenstrauss_min_dim
from umap import UMAP
```

## 3.15 Feature selection

``` python
from sklearn.feature_selection import SelectKBest
from sklearn.feature_selection import SelectPercentile
from sklearn.feature_selection import SelectFromModel
from sklearn.feature_selection import VarianceThreshold
from sklearn.feature_selection import RFE
from sklearn.feature_selection import RFECV
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.feature_selection import SelectFpr
from sklearn.feature_selection import SelectFdr
from sklearn.feature_selection import SelectFwe
from sklearn.feature_selection import GenericUnivariateSelect
from sklearn.feature_selection import chi2
from sklearn.feature_selection import f_classif
from sklearn.feature_selection import f_regression
from sklearn.feature_selection import r_regression
from sklearn.feature_selection import mutual_info_classif
from sklearn.feature_selection import mutual_info_regression
```

## 3.16 Feature extraction

``` python
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction import FeatureHasher
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.feature_extraction.image import PatchExtractor
from sklearn.feature_extraction.image import extract_patches_2d
from sklearn.feature_extraction.image import reconstruct_from_patches_2d
from sklearn.feature_extraction.image import img_to_graph
from sklearn.feature_extraction.image import grid_to_graph
```

## 3.17 Model selection

``` python
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import RandomizedSearchCV
from sklearn.model_selection import KFold
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import GroupKFold
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.model_selection import RepeatedKFold
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.model_selection import LeaveOneOut
from sklearn.model_selection import LeavePOut
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.model_selection import LeavePGroupsOut
from sklearn.model_selection import TimeSeriesSplit
from sklearn.model_selection import ShuffleSplit
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.model_selection import GroupShuffleSplit
from sklearn.model_selection import PredefinedSplit
from sklearn.model_selection import ParameterGrid
from sklearn.model_selection import ParameterSampler
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import cross_validate
from sklearn.model_selection import cross_val_predict
from sklearn.model_selection import learning_curve
from sklearn.model_selection import validation_curve
from sklearn.model_selection import permutation_test_score
from sklearn.model_selection import LearningCurveDisplay
from sklearn.model_selection import ValidationCurveDisplay
from sklearn.experimental import enable_halving_search_cv
from sklearn.model_selection import HalvingGridSearchCV
from sklearn.model_selection import HalvingRandomSearchCV
```

## 3.18 Classification metrics

``` python
from sklearn.metrics import accuracy_score
from sklearn.metrics import balanced_accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import fbeta_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.metrics import roc_auc_score
from sklearn.metrics import roc_curve
from sklearn.metrics import auc
from sklearn.metrics import precision_recall_curve
from sklearn.metrics import precision_recall_fscore_support
from sklearn.metrics import average_precision_score
from sklearn.metrics import log_loss
from sklearn.metrics import hinge_loss
from sklearn.metrics import hamming_loss
from sklearn.metrics import zero_one_loss
from sklearn.metrics import jaccard_score
from sklearn.metrics import matthews_corrcoef
from sklearn.metrics import cohen_kappa_score
from sklearn.metrics import brier_score_loss
from sklearn.metrics import top_k_accuracy_score
from sklearn.metrics import multilabel_confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import RocCurveDisplay
from sklearn.metrics import PrecisionRecallDisplay
from sklearn.metrics import DetCurveDisplay
```

## 3.19 Regression metrics

``` python
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import root_mean_squared_error
from sklearn.metrics import mean_squared_log_error
from sklearn.metrics import root_mean_squared_log_error
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.metrics import median_absolute_error
from sklearn.metrics import r2_score
from sklearn.metrics import explained_variance_score
from sklearn.metrics import max_error
from sklearn.metrics import mean_poisson_deviance
from sklearn.metrics import mean_gamma_deviance
from sklearn.metrics import mean_tweedie_deviance
from sklearn.metrics import mean_pinball_loss
from sklearn.metrics import d2_absolute_error_score
from sklearn.metrics import d2_pinball_score
from sklearn.metrics import d2_tweedie_score
from sklearn.metrics import PredictionErrorDisplay
```

## 3.20 Clustering metrics

``` python
from sklearn.metrics import silhouette_score
from sklearn.metrics import silhouette_samples
from sklearn.metrics import davies_bouldin_score
from sklearn.metrics import calinski_harabasz_score
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics import rand_score
from sklearn.metrics import adjusted_mutual_info_score
from sklearn.metrics import normalized_mutual_info_score
from sklearn.metrics import mutual_info_score
from sklearn.metrics import homogeneity_score
from sklearn.metrics import completeness_score
from sklearn.metrics import v_measure_score
from sklearn.metrics import homogeneity_completeness_v_measure
from sklearn.metrics import fowlkes_mallows_score
from sklearn.metrics.cluster import contingency_matrix
from sklearn.metrics.cluster import pair_confusion_matrix
```

## 3.21 Similarity

``` python
from sklearn.metrics import DistanceMetric
from sklearn.metrics import pairwise_distances
from sklearn.metrics import pairwise_distances_argmin
from sklearn.metrics import pairwise_distances_argmin_min
from sklearn.metrics import pairwise_distances_chunked
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics.pairwise import cosine_distances
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.metrics.pairwise import manhattan_distances
from sklearn.metrics.pairwise import haversine_distances
from sklearn.metrics.pairwise import nan_euclidean_distances
from sklearn.metrics.pairwise import linear_kernel
from sklearn.metrics.pairwise import polynomial_kernel
from sklearn.metrics.pairwise import sigmoid_kernel
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.metrics.pairwise import laplacian_kernel
from sklearn.metrics.pairwise import chi2_kernel
from sklearn.metrics.pairwise import pairwise_kernels
```

## 3.22 Anomaly detection

``` python
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.covariance import EllipticEnvelope
from sklearn.linear_model import SGDOneClassSVM
from pyod.models.knn import KNN
from pyod.models.lof import LOF
from pyod.models.iforest import IForest
from pyod.models.ocsvm import OCSVM
from pyod.models.hbos import HBOS
from pyod.models.copod import COPOD
from pyod.models.ecod import ECOD
from pyod.models.abod import ABOD
from pyod.models.cblof import CBLOF
from pyod.models.pca import PCA
from pyod.models.auto_encoder import AutoEncoder
```

## 3.23 Pipelines

``` python
from sklearn.pipeline import Pipeline
from sklearn.pipeline import make_pipeline
from sklearn.pipeline import FeatureUnion
from sklearn.pipeline import make_union
from sklearn.compose import ColumnTransformer
from sklearn.compose import TransformedTargetRegressor
from sklearn.compose import make_column_transformer
from sklearn.compose import make_column_selector
```

## 3.24 Multiclass

``` python
from sklearn.multiclass import OneVsRestClassifier
from sklearn.multiclass import OneVsOneClassifier
from sklearn.multiclass import OutputCodeClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.multioutput import MultiOutputRegressor
from sklearn.multioutput import ClassifierChain
from sklearn.multioutput import RegressorChain
```

## 3.25 Semi-supervised

``` python
from sklearn.semi_supervised import LabelPropagation
from sklearn.semi_supervised import LabelSpreading
from sklearn.semi_supervised import SelfTrainingClassifier
```

## 3.26 Covariance

``` python
from sklearn.covariance import EmpiricalCovariance
from sklearn.covariance import ShrunkCovariance
from sklearn.covariance import LedoitWolf
from sklearn.covariance import OAS
from sklearn.covariance import GraphicalLasso
from sklearn.covariance import GraphicalLassoCV
from sklearn.covariance import MinCovDet
from sklearn.covariance import EllipticEnvelope
```

## 3.27 Calibration

``` python
from sklearn.calibration import CalibratedClassifierCV
from sklearn.calibration import calibration_curve
from sklearn.calibration import CalibrationDisplay
from sklearn.isotonic import IsotonicRegression
```

## 3.28 Explainability

``` python
from sklearn.inspection import permutation_importance
from sklearn.inspection import partial_dependence
from sklearn.inspection import PartialDependenceDisplay
from sklearn.inspection import DecisionBoundaryDisplay
import shap
import lime
from shap import TreeExplainer
from shap import KernelExplainer
from shap import DeepExplainer
from shap import LinearExplainer
from shap import GradientExplainer
from shap import Explainer
from lime.lime_tabular import LimeTabularExplainer
from lime.lime_text import LimeTextExplainer
from lime.lime_image import LimeImageExplainer
```

## 3.29 Dummy models

``` python
from sklearn.dummy import DummyClassifier
from sklearn.dummy import DummyRegressor
```

## 3.30 Datasets

``` python
from sklearn.datasets import load_iris
from sklearn.datasets import load_wine
from sklearn.datasets import load_breast_cancer
from sklearn.datasets import load_digits
from sklearn.datasets import load_diabetes
from sklearn.datasets import load_linnerud
from sklearn.datasets import load_sample_image
from sklearn.datasets import load_sample_images
from sklearn.datasets import load_files
from sklearn.datasets import load_svmlight_file
from sklearn.datasets import fetch_california_housing
from sklearn.datasets import fetch_20newsgroups
from sklearn.datasets import fetch_20newsgroups_vectorized
from sklearn.datasets import fetch_openml
from sklearn.datasets import fetch_covtype
from sklearn.datasets import fetch_olivetti_faces
from sklearn.datasets import fetch_lfw_people
from sklearn.datasets import fetch_lfw_pairs
from sklearn.datasets import fetch_rcv1
from sklearn.datasets import fetch_kddcup99
from sklearn.datasets import make_classification
from sklearn.datasets import make_regression
from sklearn.datasets import make_blobs
from sklearn.datasets import make_moons
from sklearn.datasets import make_circles
from sklearn.datasets import make_multilabel_classification
from sklearn.datasets import make_gaussian_quantiles
from sklearn.datasets import make_swiss_roll
from sklearn.datasets import make_s_curve
from sklearn.datasets import make_biclusters
from sklearn.datasets import make_checkerboard
from sklearn.datasets import make_friedman1
from sklearn.datasets import make_friedman2
from sklearn.datasets import make_friedman3
from sklearn.datasets import make_sparse_coded_signal
from sklearn.datasets import make_sparse_spd_matrix
from sklearn.datasets import make_spd_matrix
from sklearn.datasets import make_low_rank_matrix
```

## 3.31 Utilities

``` python
from sklearn.utils import shuffle
from sklearn.utils import resample
from sklearn.utils import check_random_state
from sklearn.utils import Bunch
from sklearn.utils.class_weight import compute_class_weight
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.utils.validation import check_array
from sklearn.utils.validation import check_X_y
from sklearn.utils.validation import check_is_fitted
from sklearn.base import BaseEstimator
from sklearn.base import TransformerMixin
from sklearn.base import ClassifierMixin
from sklearn.base import RegressorMixin
from sklearn.base import ClusterMixin
from sklearn.base import clone
from sklearn import set_config
from sklearn import get_config
```

## 4.1 XGBoost

``` python
import xgboost as xgb
from xgboost import XGBClassifier
from xgboost import XGBRegressor
from xgboost import XGBRanker
from xgboost import XGBRFClassifier
from xgboost import XGBRFRegressor
from xgboost import DMatrix
from xgboost import Booster
from xgboost import train
from xgboost import cv
from xgboost import plot_importance
from xgboost import plot_tree
```

## 4.2 LightGBM

``` python
import lightgbm as lgb
from lightgbm import LGBMClassifier
from lightgbm import LGBMRegressor
from lightgbm import LGBMRanker
from lightgbm import Dataset
from lightgbm import Booster
from lightgbm import train
from lightgbm import cv
from lightgbm import early_stopping
from lightgbm import plot_importance
from lightgbm import plot_tree
```

## 4.3 CatBoost

``` python
import catboost
from catboost import CatBoost
from catboost import CatBoostClassifier
from catboost import CatBoostRegressor
from catboost import CatBoostRanker
from catboost import Pool
from catboost import cv
```

## 4.4 Imbalanced learning

``` python
from imblearn.over_sampling import SMOTE
from imblearn.over_sampling import ADASYN
from imblearn.over_sampling import RandomOverSampler
from imblearn.over_sampling import BorderlineSMOTE
from imblearn.over_sampling import SVMSMOTE
from imblearn.over_sampling import SMOTENC
from imblearn.over_sampling import SMOTEN
from imblearn.over_sampling import KMeansSMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.under_sampling import NearMiss
from imblearn.under_sampling import TomekLinks
from imblearn.under_sampling import EditedNearestNeighbours
from imblearn.under_sampling import ClusterCentroids
from imblearn.under_sampling import AllKNN
from imblearn.under_sampling import OneSidedSelection
from imblearn.under_sampling import CondensedNearestNeighbour
from imblearn.combine import SMOTEENN
from imblearn.combine import SMOTETomek
from imblearn.ensemble import BalancedRandomForestClassifier
from imblearn.ensemble import BalancedBaggingClassifier
from imblearn.ensemble import EasyEnsembleClassifier
from imblearn.ensemble import RUSBoostClassifier
from imblearn.pipeline import Pipeline
from imblearn.metrics import classification_report_imbalanced
from imblearn.metrics import geometric_mean_score
```

## 4.5 Association rules

``` python
from mlxtend.frequent_patterns import apriori
from mlxtend.frequent_patterns import fpgrowth
from mlxtend.frequent_patterns import fpmax
from mlxtend.frequent_patterns import association_rules
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.feature_selection import SequentialFeatureSelector
from mlxtend.feature_selection import ExhaustiveFeatureSelector
from mlxtend.plotting import plot_decision_regions
```

## 4.6 AutoML

``` python
import optuna
import hyperopt
import h2o
from optuna import create_study
from optuna.samplers import TPESampler
from optuna.samplers import RandomSampler
from optuna.pruners import MedianPruner
from hyperopt import fmin
from hyperopt import tpe
from hyperopt import hp
from hyperopt import Trials
from pycaret.classification import ClassificationExperiment
from pycaret.regression import RegressionExperiment
from pycaret.clustering import ClusteringExperiment
from pycaret.anomaly import AnomalyExperiment
from tpot import TPOTClassifier
from tpot import TPOTRegressor
from autogluon.tabular import TabularPredictor
from h2o.automl import H2OAutoML
```

## 5.1 Text processing

``` python
import re
import regex
import string
import unicodedata
import nltk
import spacy
import gensim
from collections import Counter
from collections import defaultdict
from difflib import SequenceMatcher
from difflib import get_close_matches
```

## 5.2 Tokenization

``` python
from nltk.tokenize import word_tokenize
from nltk.tokenize import sent_tokenize
from nltk.tokenize import wordpunct_tokenize
from nltk.tokenize import RegexpTokenizer
from nltk.tokenize import WhitespaceTokenizer
from nltk.tokenize import TweetTokenizer
from nltk.tokenize import TreebankWordTokenizer
from nltk.tokenize import PunktSentenceTokenizer
from nltk.tokenize import MWETokenizer
from nltk.tokenize import casual_tokenize
```

## 5.3 Stemming

``` python
from nltk.stem import PorterStemmer
from nltk.stem import SnowballStemmer
from nltk.stem import LancasterStemmer
from nltk.stem import RegexpStemmer
from nltk.stem import ISRIStemmer
```

## 5.4 Lemmatization

``` python
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet
```

## 5.5 Corpora

``` python
from nltk.corpus import stopwords
from nltk.corpus import wordnet
from nltk.corpus import words
from nltk.corpus import brown
from nltk.corpus import gutenberg
from nltk.corpus import reuters
from nltk.corpus import movie_reviews
from nltk.corpus import twitter_samples
from nltk.corpus import treebank
from nltk.corpus import names
from nltk.corpus import inaugural
from nltk.corpus import webtext
from nltk.corpus import cmudict
from nltk.corpus import sentiwordnet
```

## 5.6 POS and NER

``` python
from nltk import pos_tag
from nltk import pos_tag_sents
from nltk import ne_chunk
from nltk import ne_chunk_sents
from nltk.tag import DefaultTagger
from nltk.tag import UnigramTagger
from nltk.tag import BigramTagger
from nltk.tag import TrigramTagger
from nltk.tag import RegexpTagger
from nltk.tag import PerceptronTagger
from nltk.chunk import RegexpParser
from nltk.chunk import tree2conlltags
from nltk.chunk import conlltags2tree
```

## 5.7 N-grams

``` python
from nltk import ngrams
from nltk import bigrams
from nltk import trigrams
from nltk import FreqDist
from nltk import ConditionalFreqDist
from nltk import Text
from nltk import TextCollection
from nltk.collocations import BigramCollocationFinder
from nltk.collocations import TrigramCollocationFinder
from nltk.metrics import BigramAssocMeasures
from nltk.metrics import TrigramAssocMeasures
```

## 5.8 Sentiment

``` python
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.classify import NaiveBayesClassifier
from nltk.classify import MaxentClassifier
from nltk.classify import DecisionTreeClassifier
from nltk.classify import SklearnClassifier
from nltk.classify.util import accuracy
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
from textblob import Word
from textblob import Sentence
```

## 5.9 Language models

``` python
from nltk.lm import MLE
from nltk.lm import Laplace
from nltk.lm import Lidstone
from nltk.lm import KneserNeyInterpolated
from nltk.lm import WittenBellInterpolated
from nltk.lm import Vocabulary
from nltk.lm.preprocessing import padded_everygram_pipeline
from nltk.translate.bleu_score import sentence_bleu
from nltk.translate.bleu_score import corpus_bleu
from nltk.translate.bleu_score import SmoothingFunction
from nltk.translate.meteor_score import meteor_score
from nltk.metrics.distance import edit_distance
from nltk.metrics.distance import jaccard_distance
```

## 5.10 Scikit-learn NLP

``` python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics.pairwise import cosine_distances
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.decomposition import TruncatedSVD
from sklearn.decomposition import NMF
from sklearn.naive_bayes import MultinomialNB
from sklearn.naive_bayes import BernoulliNB
from sklearn.naive_bayes import ComplementNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
```

## 5.11 spaCy

``` python
import spacy
from spacy import displacy
from spacy.tokens import Doc
from spacy.tokens import Token
from spacy.tokens import Span
from spacy.tokens import DocBin
from spacy.tokenizer import Tokenizer
from spacy.matcher import Matcher
from spacy.matcher import PhraseMatcher
from spacy.matcher import DependencyMatcher
from spacy.pipeline import EntityRuler
from spacy.pipeline import EntityRecognizer
from spacy.pipeline import TextCategorizer
from spacy.pipeline import Sentencizer
from spacy.language import Language
from spacy.training import Example
from spacy.vocab import Vocab
from spacy.lang.en import English
from spacy.lang.en.stop_words import STOP_WORDS
```

## 5.12 Gensim

``` python
from gensim.models import Word2Vec
from gensim.models import Doc2Vec
from gensim.models import FastText
from gensim.models import KeyedVectors
from gensim.models import LdaModel
from gensim.models import LdaMulticore
from gensim.models import LsiModel
from gensim.models import HdpModel
from gensim.models import TfidfModel
from gensim.models import CoherenceModel
from gensim.models import Phrases
from gensim.models.phrases import Phraser
from gensim.models.doc2vec import TaggedDocument
from gensim.models.word2vec import LineSentence
from gensim.corpora import Dictionary
from gensim.corpora import MmCorpus
from gensim.utils import simple_preprocess
from gensim.parsing.preprocessing import remove_stopwords
from gensim.similarities import MatrixSimilarity
from gensim.similarities import SparseMatrixSimilarity
import gensim.downloader as api
```

## 5.13 Keywords

``` python
from keybert import KeyBERT
from rake_nltk import Rake
from yake import KeywordExtractor
from bertopic import BERTopic
from bertopic.representation import KeyBERTInspired
from bertopic.vectorizers import ClassTfidfTransformer
```

## 5.14 Summarization

``` python
from sumy.parsers.plaintext import PlaintextParser
from sumy.parsers.html import HtmlParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lsa import LsaSummarizer
from sumy.summarizers.lex_rank import LexRankSummarizer
from sumy.summarizers.text_rank import TextRankSummarizer
from sumy.summarizers.luhn import LuhnSummarizer
from sumy.summarizers.kl import KLSummarizer
from sumy.summarizers.edmundson import EdmundsonSummarizer
```

## 5.15 Translation

``` python
from langdetect import detect
from langdetect import detect_langs
from langdetect import DetectorFactory
from lingua import Language
from lingua import LanguageDetectorBuilder
from deep_translator import GoogleTranslator
from deep_translator import MyMemoryTranslator
from deep_translator import DeepL
from indicnlp.tokenize import indic_tokenize
from indicnlp.normalize.indic_normalize import IndicNormalizerFactory
from indicnlp.transliterate.unicode_transliterate import UnicodeIndicTransliterator
```

## 5.16 Fuzzy matching

``` python
from spellchecker import SpellChecker
from textblob import TextBlob
from rapidfuzz import fuzz
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
from rapidfuzz.distance import JaroWinkler
from rapidfuzz.distance import Hamming
from rapidfuzz.distance import Jaccard
```

## 5.17 Other NLP

``` python
import stanza
import fasttext
import flair
from stanza import Pipeline
from flair.data import Sentence
from flair.models import SequenceTagger
from flair.models import TextClassifier
from flair.embeddings import WordEmbeddings
from flair.embeddings import TransformerWordEmbeddings
from rank_bm25 import BM25Okapi
from rank_bm25 import BM25L
from rank_bm25 import BM25Plus
```

## 6.1 TensorFlow and Keras

``` python
import tensorflow as tf
import keras
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras import models
from tensorflow.keras import backend
```

## 6.2 Models

``` python
from tensorflow.keras.models import Sequential
from tensorflow.keras.models import Model
from tensorflow.keras.models import load_model
from tensorflow.keras.models import clone_model
from tensorflow.keras.models import model_from_json
```

## 6.3 ANN

``` python
from tensorflow.keras.layers import Input
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Flatten
from tensorflow.keras.layers import Dropout
from tensorflow.keras.layers import Activation
from tensorflow.keras.layers import BatchNormalization
from tensorflow.keras.layers import LayerNormalization
from tensorflow.keras.layers import Reshape
from tensorflow.keras.layers import Lambda
from tensorflow.keras.layers import GaussianNoise
from tensorflow.keras.layers import GaussianDropout
from tensorflow.keras.layers import ActivityRegularization
```

## 6.4 CNN

``` python
from tensorflow.keras.layers import Conv1D
from tensorflow.keras.layers import Conv2D
from tensorflow.keras.layers import Conv3D
from tensorflow.keras.layers import Conv1DTranspose
from tensorflow.keras.layers import Conv2DTranspose
from tensorflow.keras.layers import Conv3DTranspose
from tensorflow.keras.layers import SeparableConv1D
from tensorflow.keras.layers import SeparableConv2D
from tensorflow.keras.layers import DepthwiseConv2D
from tensorflow.keras.layers import MaxPooling1D
from tensorflow.keras.layers import MaxPooling2D
from tensorflow.keras.layers import MaxPooling3D
from tensorflow.keras.layers import AveragePooling1D
from tensorflow.keras.layers import AveragePooling2D
from tensorflow.keras.layers import AveragePooling3D
from tensorflow.keras.layers import GlobalAveragePooling1D
from tensorflow.keras.layers import GlobalAveragePooling2D
from tensorflow.keras.layers import GlobalAveragePooling3D
from tensorflow.keras.layers import GlobalMaxPooling1D
from tensorflow.keras.layers import GlobalMaxPooling2D
from tensorflow.keras.layers import GlobalMaxPooling3D
from tensorflow.keras.layers import ZeroPadding2D
from tensorflow.keras.layers import UpSampling2D
from tensorflow.keras.layers import Cropping2D
from tensorflow.keras.layers import SpatialDropout2D
```

## 6.5 RNN

``` python
from tensorflow.keras.layers import RNN
from tensorflow.keras.layers import SimpleRNN
from tensorflow.keras.layers import SimpleRNNCell
from tensorflow.keras.layers import LSTM
from tensorflow.keras.layers import LSTMCell
from tensorflow.keras.layers import GRU
from tensorflow.keras.layers import GRUCell
from tensorflow.keras.layers import Bidirectional
from tensorflow.keras.layers import TimeDistributed
from tensorflow.keras.layers import ConvLSTM2D
from tensorflow.keras.layers import RepeatVector
from tensorflow.keras.layers import Embedding
from tensorflow.keras.layers import Masking
```

## 6.6 Attention

``` python
from tensorflow.keras.layers import Attention
from tensorflow.keras.layers import AdditiveAttention
from tensorflow.keras.layers import MultiHeadAttention
from tensorflow.keras.layers import Embedding
from tensorflow.keras.layers import LayerNormalization
from tensorflow.keras.layers import TextVectorization
from tensorflow.keras.layers import Add
from tensorflow.keras.layers import Concatenate
```

## 6.7 Activations

``` python
from tensorflow.keras.activations import relu
from tensorflow.keras.activations import sigmoid
from tensorflow.keras.activations import softmax
from tensorflow.keras.activations import tanh
from tensorflow.keras.activations import elu
from tensorflow.keras.activations import selu
from tensorflow.keras.activations import gelu
from tensorflow.keras.activations import softplus
from tensorflow.keras.activations import softsign
from tensorflow.keras.activations import swish
from tensorflow.keras.activations import linear
from tensorflow.keras.activations import exponential
from tensorflow.keras.layers import ReLU
from tensorflow.keras.layers import LeakyReLU
from tensorflow.keras.layers import PReLU
from tensorflow.keras.layers import ELU
from tensorflow.keras.layers import Softmax
```

## 6.8 Optimizers

``` python
from tensorflow.keras.optimizers import SGD
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.optimizers import AdamW
from tensorflow.keras.optimizers import RMSprop
from tensorflow.keras.optimizers import Adagrad
from tensorflow.keras.optimizers import Adadelta
from tensorflow.keras.optimizers import Adamax
from tensorflow.keras.optimizers import Nadam
from tensorflow.keras.optimizers import Ftrl
from tensorflow.keras.optimizers.schedules import ExponentialDecay
from tensorflow.keras.optimizers.schedules import CosineDecay
from tensorflow.keras.optimizers.schedules import PolynomialDecay
from tensorflow.keras.optimizers.schedules import PiecewiseConstantDecay
```

## 6.9 Losses

``` python
from tensorflow.keras.losses import BinaryCrossentropy
from tensorflow.keras.losses import CategoricalCrossentropy
from tensorflow.keras.losses import SparseCategoricalCrossentropy
from tensorflow.keras.losses import MeanSquaredError
from tensorflow.keras.losses import MeanAbsoluteError
from tensorflow.keras.losses import MeanAbsolutePercentageError
from tensorflow.keras.losses import MeanSquaredLogarithmicError
from tensorflow.keras.losses import Huber
from tensorflow.keras.losses import Hinge
from tensorflow.keras.losses import SquaredHinge
from tensorflow.keras.losses import CategoricalHinge
from tensorflow.keras.losses import KLDivergence
from tensorflow.keras.losses import Poisson
from tensorflow.keras.losses import CosineSimilarity
from tensorflow.keras.losses import LogCosh
from tensorflow.keras.losses import BinaryFocalCrossentropy
from tensorflow.keras.losses import CategoricalFocalCrossentropy
```

## 6.10 Metrics

``` python
from tensorflow.keras.metrics import Accuracy
from tensorflow.keras.metrics import BinaryAccuracy
from tensorflow.keras.metrics import CategoricalAccuracy
from tensorflow.keras.metrics import SparseCategoricalAccuracy
from tensorflow.keras.metrics import Precision
from tensorflow.keras.metrics import Recall
from tensorflow.keras.metrics import F1Score
from tensorflow.keras.metrics import AUC
from tensorflow.keras.metrics import MeanSquaredError
from tensorflow.keras.metrics import MeanAbsoluteError
from tensorflow.keras.metrics import RootMeanSquaredError
from tensorflow.keras.metrics import MeanIoU
from tensorflow.keras.metrics import TruePositives
from tensorflow.keras.metrics import TrueNegatives
from tensorflow.keras.metrics import FalsePositives
from tensorflow.keras.metrics import FalseNegatives
from tensorflow.keras.metrics import TopKCategoricalAccuracy
```

## 6.11 Callbacks

``` python
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.callbacks import ReduceLROnPlateau
from tensorflow.keras.callbacks import TensorBoard
from tensorflow.keras.callbacks import LearningRateScheduler
from tensorflow.keras.callbacks import CSVLogger
from tensorflow.keras.callbacks import TerminateOnNaN
from tensorflow.keras.callbacks import LambdaCallback
from tensorflow.keras.callbacks import BackupAndRestore
```

## 6.12 Initialization

``` python
from tensorflow.keras.initializers import RandomNormal
from tensorflow.keras.initializers import RandomUniform
from tensorflow.keras.initializers import GlorotNormal
from tensorflow.keras.initializers import GlorotUniform
from tensorflow.keras.initializers import HeNormal
from tensorflow.keras.initializers import HeUniform
from tensorflow.keras.initializers import LecunNormal
from tensorflow.keras.initializers import LecunUniform
from tensorflow.keras.initializers import Orthogonal
from tensorflow.keras.initializers import Zeros
from tensorflow.keras.initializers import Ones
from tensorflow.keras.regularizers import L1
from tensorflow.keras.regularizers import L2
from tensorflow.keras.regularizers import L1L2
from tensorflow.keras.constraints import MaxNorm
from tensorflow.keras.constraints import MinMaxNorm
from tensorflow.keras.constraints import NonNeg
from tensorflow.keras.constraints import UnitNorm
```

## 6.13 Pretrained models

``` python
from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications import VGG19
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications import ResNet101
from tensorflow.keras.applications import ResNet152
from tensorflow.keras.applications import ResNet50V2
from tensorflow.keras.applications import InceptionV3
from tensorflow.keras.applications import InceptionResNetV2
from tensorflow.keras.applications import MobileNet
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications import MobileNetV3Small
from tensorflow.keras.applications import MobileNetV3Large
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.applications import DenseNet169
from tensorflow.keras.applications import DenseNet201
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications import EfficientNetB1
from tensorflow.keras.applications import EfficientNetB7
from tensorflow.keras.applications import EfficientNetV2B0
from tensorflow.keras.applications import Xception
from tensorflow.keras.applications import NASNetMobile
from tensorflow.keras.applications import NASNetLarge
from tensorflow.keras.applications import ConvNeXtTiny
from tensorflow.keras.applications import ConvNeXtBase
```

## 6.14 Datasets

``` python
from tensorflow.keras.datasets import mnist
from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.datasets import cifar100
from tensorflow.keras.datasets import imdb
from tensorflow.keras.datasets import reuters
from tensorflow.keras.datasets import boston_housing
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.utils import plot_model
from tensorflow.keras.utils import image_dataset_from_directory
from tensorflow.keras.utils import text_dataset_from_directory
from tensorflow.keras.utils import load_img
from tensorflow.keras.utils import img_to_array
from tensorflow.keras.utils import array_to_img
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import Rescaling
from tensorflow.keras.layers import Resizing
from tensorflow.keras.layers import RandomFlip
from tensorflow.keras.layers import RandomRotation
from tensorflow.keras.layers import RandomZoom
from tensorflow.keras.layers import RandomContrast
from tensorflow.keras.layers import RandomTranslation
from tensorflow.data import Dataset
```

## 7.1 PyTorch

``` python
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchaudio
from torch import Tensor
from torch import tensor
from torch import zeros
from torch import ones
from torch import rand
from torch import randn
from torch import arange
from torch import matmul
from torch import cat
from torch import stack
from torch import no_grad
from torch import inference_mode
from torch import manual_seed
```

## 7.2 Layers

``` python
from torch.nn import Module
from torch.nn import Sequential
from torch.nn import ModuleList
from torch.nn import ModuleDict
from torch.nn import Parameter
from torch.nn import Linear
from torch.nn import LazyLinear
from torch.nn import Flatten
from torch.nn import Unflatten
from torch.nn import Dropout
from torch.nn import Dropout1d
from torch.nn import Dropout2d
from torch.nn import Dropout3d
from torch.nn import BatchNorm1d
from torch.nn import BatchNorm2d
from torch.nn import BatchNorm3d
from torch.nn import LayerNorm
from torch.nn import GroupNorm
from torch.nn import InstanceNorm2d
from torch.nn import RMSNorm
```

## 7.3 CNN

``` python
from torch.nn import Conv1d
from torch.nn import Conv2d
from torch.nn import Conv3d
from torch.nn import ConvTranspose1d
from torch.nn import ConvTranspose2d
from torch.nn import ConvTranspose3d
from torch.nn import MaxPool1d
from torch.nn import MaxPool2d
from torch.nn import MaxPool3d
from torch.nn import AvgPool1d
from torch.nn import AvgPool2d
from torch.nn import AvgPool3d
from torch.nn import AdaptiveAvgPool1d
from torch.nn import AdaptiveAvgPool2d
from torch.nn import AdaptiveMaxPool2d
from torch.nn import Upsample
from torch.nn import ZeroPad2d
```

## 7.4 RNN and transformers

``` python
from torch.nn import RNN
from torch.nn import RNNCell
from torch.nn import LSTM
from torch.nn import LSTMCell
from torch.nn import GRU
from torch.nn import GRUCell
from torch.nn import Embedding
from torch.nn import EmbeddingBag
from torch.nn import MultiheadAttention
from torch.nn import Transformer
from torch.nn import TransformerEncoder
from torch.nn import TransformerEncoderLayer
from torch.nn import TransformerDecoder
from torch.nn import TransformerDecoderLayer
from torch.nn.functional import scaled_dot_product_attention
```

## 7.5 Activations

``` python
from torch.nn import ReLU
from torch.nn import ReLU6
from torch.nn import LeakyReLU
from torch.nn import PReLU
from torch.nn import ELU
from torch.nn import SELU
from torch.nn import GELU
from torch.nn import Sigmoid
from torch.nn import Tanh
from torch.nn import Softmax
from torch.nn import LogSoftmax
from torch.nn import Softplus
from torch.nn import Softsign
from torch.nn import SiLU
from torch.nn import Mish
from torch.nn import Hardswish
```

## 7.6 Losses

``` python
from torch.nn import CrossEntropyLoss
from torch.nn import BCELoss
from torch.nn import BCEWithLogitsLoss
from torch.nn import MSELoss
from torch.nn import L1Loss
from torch.nn import SmoothL1Loss
from torch.nn import HuberLoss
from torch.nn import NLLLoss
from torch.nn import KLDivLoss
from torch.nn import CTCLoss
from torch.nn import CosineEmbeddingLoss
from torch.nn import TripletMarginLoss
from torch.nn import MarginRankingLoss
from torch.nn import HingeEmbeddingLoss
from torch.nn import PoissonNLLLoss
```

## 7.7 Optimizers

``` python
from torch.optim import Adam
from torch.optim import AdamW
from torch.optim import SGD
from torch.optim import RMSprop
from torch.optim import Adagrad
from torch.optim import Adadelta
from torch.optim import Adamax
from torch.optim import NAdam
from torch.optim import RAdam
from torch.optim import LBFGS
from torch.optim.lr_scheduler import StepLR
from torch.optim.lr_scheduler import MultiStepLR
from torch.optim.lr_scheduler import ExponentialLR
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.optim.lr_scheduler import OneCycleLR
from torch.optim.lr_scheduler import CyclicLR
from torch.optim.lr_scheduler import LinearLR
from torch.optim.lr_scheduler import LambdaLR
```

## 7.8 Training

``` python
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from torch.utils.data import TensorDataset
from torch.utils.data import IterableDataset
from torch.utils.data import Subset
from torch.utils.data import ConcatDataset
from torch.utils.data import random_split
from torch.utils.data import WeightedRandomSampler
from torch.utils.data import RandomSampler
from torch.utils.data import SequentialSampler
from torch.utils.data import DistributedSampler
from torch.nn.utils import clip_grad_norm_
from torch.nn.utils import clip_grad_value_
from torch.nn.utils.rnn import pad_sequence
from torch.nn.utils.rnn import pack_padded_sequence
from torch.nn.utils.rnn import pad_packed_sequence
from torch.amp import autocast
from torch.amp import GradScaler
from torch.autograd import grad
from torch.utils.tensorboard import SummaryWriter
```

## 7.9 Vision models

``` python
from torchvision.models import alexnet
from torchvision.models import vgg16
from torchvision.models import vgg19
from torchvision.models import resnet18
from torchvision.models import resnet34
from torchvision.models import resnet50
from torchvision.models import resnet101
from torchvision.models import resnet152
from torchvision.models import densenet121
from torchvision.models import densenet169
from torchvision.models import mobilenet_v2
from torchvision.models import mobilenet_v3_large
from torchvision.models import efficientnet_b0
from torchvision.models import efficientnet_b7
from torchvision.models import inception_v3
from torchvision.models import googlenet
from torchvision.models import squeezenet1_0
from torchvision.models import shufflenet_v2_x1_0
from torchvision.models import vit_b_16
from torchvision.models import swin_t
from torchvision.models import convnext_tiny
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection import retinanet_resnet50_fpn
from torchvision.models.detection import ssd300_vgg16
from torchvision.models.segmentation import fcn_resnet50
from torchvision.models.segmentation import deeplabv3_resnet50
```

## 7.10 Vision datasets

``` python
from torchvision.datasets import MNIST
from torchvision.datasets import FashionMNIST
from torchvision.datasets import CIFAR10
from torchvision.datasets import CIFAR100
from torchvision.datasets import ImageFolder
from torchvision.datasets import ImageNet
from torchvision.datasets import CocoDetection
from torchvision.transforms import Compose
from torchvision.transforms import Resize
from torchvision.transforms import ToTensor
from torchvision.transforms import Normalize
from torchvision.transforms import RandomHorizontalFlip
from torchvision.transforms import RandomVerticalFlip
from torchvision.transforms import RandomRotation
from torchvision.transforms import RandomCrop
from torchvision.transforms import CenterCrop
from torchvision.transforms import ColorJitter
from torchvision.transforms import RandomAffine
from torchvision.transforms import RandomResizedCrop
from torchvision.transforms import Grayscale
from torchvision.transforms import GaussianBlur
```

## 8.1 Computer vision

``` python
import cv2
import skimage
import imageio
import albumentations as A
import mediapipe as mp
import dlib
import face_recognition
import pytesseract
import easyocr
import timm
import supervision as sv
from PIL import Image
from PIL import ImageDraw
from PIL import ImageFont
from PIL import ImageFilter
from PIL import ImageEnhance
from PIL import ImageOps
```

## 8.2 OpenCV

``` python
from cv2 import imread
from cv2 import imwrite
from cv2 import imshow
from cv2 import resize
from cv2 import cvtColor
from cv2 import GaussianBlur
from cv2 import medianBlur
from cv2 import bilateralFilter
from cv2 import Canny
from cv2 import Sobel
from cv2 import Laplacian
from cv2 import threshold
from cv2 import adaptiveThreshold
from cv2 import findContours
from cv2 import drawContours
from cv2 import boundingRect
from cv2 import rectangle
from cv2 import circle
from cv2 import putText
from cv2 import line
from cv2 import erode
from cv2 import dilate
from cv2 import morphologyEx
from cv2 import equalizeHist
from cv2 import calcHist
from cv2 import VideoCapture
from cv2 import VideoWriter
from cv2 import CascadeClassifier
from cv2 import ORB_create
from cv2 import SIFT_create
from cv2 import BFMatcher
```

## 8.3 Scikit-image

``` python
from skimage import io
from skimage import filters
from skimage import feature
from skimage import morphology
from skimage import segmentation
from skimage import exposure
from skimage import measure
from skimage.color import rgb2gray
from skimage.color import rgb2hsv
from skimage.transform import resize
from skimage.transform import rotate
from skimage.feature import hog
from skimage.feature import canny
from skimage.feature import local_binary_pattern
from skimage.feature import graycomatrix
from skimage.feature import graycoprops
from skimage.filters import sobel
from skimage.filters import gaussian
from skimage.filters import threshold_otsu
from skimage.metrics import structural_similarity
from skimage.metrics import peak_signal_noise_ratio
```

## 8.4 Detection

``` python
from ultralytics import YOLO
from ultralytics import SAM
from ultralytics import FastSAM
from ultralytics import RTDETR
from ultralytics import YOLOWorld
from segment_anything import sam_model_registry
from segment_anything import SamPredictor
from segment_anything import SamAutomaticMaskGenerator
from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg
from detectron2 import model_zoo
from mmdet.apis import init_detector
from mmdet.apis import inference_detector
```

## 8.5 Face recognition

``` python
from deepface import DeepFace
from insightface.app import FaceAnalysis
from facenet_pytorch import MTCNN
from facenet_pytorch import InceptionResnetV1
from face_recognition import face_locations
from face_recognition import face_encodings
from face_recognition import compare_faces
from face_recognition import face_distance
from face_recognition import face_landmarks
```

## 8.6 OCR

``` python
from paddleocr import PaddleOCR
from easyocr import Reader
from pytesseract import image_to_string
from pytesseract import image_to_data
import pymupdf
import pdfplumber
import docx
from pypdf import PdfReader
from pypdf import PdfWriter
from docx import Document
from pdf2image import convert_from_path
from pdf2image import convert_from_bytes
from bs4 import BeautifulSoup
from unstructured.partition.pdf import partition_pdf
```

## 9.1 Transformers

``` python
import transformers
from transformers import pipeline
from transformers import AutoConfig
from transformers import AutoTokenizer
from transformers import AutoModel
from transformers import AutoProcessor
from transformers import AutoImageProcessor
from transformers import AutoFeatureExtractor
from transformers import AutoModelForCausalLM
from transformers import AutoModelForMaskedLM
from transformers import AutoModelForSeq2SeqLM
from transformers import AutoModelForSequenceClassification
from transformers import AutoModelForTokenClassification
from transformers import AutoModelForQuestionAnswering
from transformers import AutoModelForMultipleChoice
from transformers import AutoModelForImageClassification
from transformers import AutoModelForObjectDetection
from transformers import AutoModelForSemanticSegmentation
from transformers import AutoModelForSpeechSeq2Seq
from transformers import AutoModelForAudioClassification
from transformers import AutoModelForCTC
```

## 9.2 BERT

``` python
from transformers import BertConfig
from transformers import BertTokenizer
from transformers import BertTokenizerFast
from transformers import BertModel
from transformers import BertForMaskedLM
from transformers import BertForSequenceClassification
from transformers import BertForTokenClassification
from transformers import BertForQuestionAnswering
from transformers import BertForMultipleChoice
```

## 9.3 GPT

``` python
from transformers import GPT2Config
from transformers import GPT2Tokenizer
from transformers import GPT2TokenizerFast
from transformers import GPT2Model
from transformers import GPT2LMHeadModel
from transformers import GPT2ForSequenceClassification
from transformers import GPTNeoConfig
from transformers import GPTNeoForCausalLM
from transformers import GPTJConfig
from transformers import GPTJForCausalLM
from transformers import GPTNeoXConfig
from transformers import GPTNeoXForCausalLM
```

## 9.4 T5 and BART

``` python
from transformers import T5Config
from transformers import T5Tokenizer
from transformers import T5TokenizerFast
from transformers import T5Model
from transformers import T5EncoderModel
from transformers import T5ForConditionalGeneration
from transformers import BartConfig
from transformers import BartTokenizer
from transformers import BartTokenizerFast
from transformers import BartModel
from transformers import BartForConditionalGeneration
from transformers import BartForSequenceClassification
```

## 9.5 BERT variants

``` python
from transformers import DistilBertConfig
from transformers import DistilBertTokenizer
from transformers import DistilBertModel
from transformers import DistilBertForMaskedLM
from transformers import DistilBertForSequenceClassification
from transformers import RobertaConfig
from transformers import RobertaTokenizer
from transformers import RobertaModel
from transformers import RobertaForMaskedLM
from transformers import RobertaForSequenceClassification
from transformers import AlbertConfig
from transformers import AlbertTokenizer
from transformers import AlbertModel
from transformers import AlbertForMaskedLM
from transformers import AlbertForSequenceClassification
```

## 9.6 Open-weight LLMs

``` python
from transformers import LlamaConfig
from transformers import LlamaTokenizer
from transformers import LlamaModel
from transformers import LlamaForCausalLM
from transformers import MistralConfig
from transformers import MistralModel
from transformers import MistralForCausalLM
from transformers import MixtralConfig
from transformers import MixtralForCausalLM
from transformers import GemmaConfig
from transformers import GemmaForCausalLM
from transformers import Gemma2ForCausalLM
from transformers import Gemma3ForConditionalGeneration
from transformers import Qwen2Config
from transformers import Qwen2ForCausalLM
from transformers import Qwen3ForCausalLM
from transformers import PhiConfig
from transformers import PhiForCausalLM
from transformers import Phi3ForCausalLM
from transformers import FalconConfig
from transformers import FalconForCausalLM
from transformers import BloomConfig
from transformers import BloomForCausalLM
from transformers import OPTConfig
from transformers import OPTForCausalLM
```

## 9.7 Training

``` python
from transformers import Trainer
from transformers import TrainingArguments
from transformers import Seq2SeqTrainer
from transformers import Seq2SeqTrainingArguments
from transformers import EarlyStoppingCallback
from transformers import TrainerCallback
from transformers import DataCollatorWithPadding
from transformers import DataCollatorForLanguageModeling
from transformers import DataCollatorForSeq2Seq
from transformers import DataCollatorForTokenClassification
from transformers import DefaultDataCollator
from transformers import get_scheduler
from transformers import get_linear_schedule_with_warmup
from transformers import get_cosine_schedule_with_warmup
from transformers import set_seed
from transformers import BitsAndBytesConfig
```

## 9.8 Generation

``` python
from transformers import GenerationConfig
from transformers import TextStreamer
from transformers import TextIteratorStreamer
from transformers import StoppingCriteria
from transformers import StoppingCriteriaList
from transformers import LogitsProcessor
from transformers import LogitsProcessorList
from transformers import TemperatureLogitsWarper
from transformers import TopKLogitsWarper
from transformers import TopPLogitsWarper
from transformers import RepetitionPenaltyLogitsProcessor
```

## 9.9 Tokenizers

``` python
import tiktoken
import sentencepiece as spm
from tokenizers import Tokenizer
from tokenizers import BertWordPieceTokenizer
from tokenizers import ByteLevelBPETokenizer
from tokenizers import SentencePieceBPETokenizer
from tokenizers import SentencePieceUnigramTokenizer
from tokenizers.models import BPE
from tokenizers.models import WordPiece
from tokenizers.models import WordLevel
from tokenizers.models import Unigram
from tokenizers.trainers import BpeTrainer
from tokenizers.trainers import WordPieceTrainer
from tokenizers.trainers import WordLevelTrainer
from tokenizers.trainers import UnigramTrainer
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.pre_tokenizers import BertPreTokenizer
from tokenizers.normalizers import Lowercase
from tokenizers.normalizers import NFKC
from tokenizers.processors import TemplateProcessing
from tokenizers.decoders import BPEDecoder
```

## 9.10 Embeddings

``` python
from sentence_transformers import SentenceTransformer
from sentence_transformers import CrossEncoder
from sentence_transformers import InputExample
from sentence_transformers import SentenceTransformerTrainer
from sentence_transformers import SentenceTransformerTrainingArguments
from sentence_transformers import util
from sentence_transformers.models import Transformer
from sentence_transformers.models import Pooling
from sentence_transformers.models import Dense
from sentence_transformers.losses import CosineSimilarityLoss
from sentence_transformers.losses import MultipleNegativesRankingLoss
from sentence_transformers.losses import ContrastiveLoss
from sentence_transformers.losses import TripletLoss
from sentence_transformers.evaluation import EmbeddingSimilarityEvaluator
from sentence_transformers.evaluation import InformationRetrievalEvaluator
```

## 9.11 Datasets and Hub

``` python
from datasets import Dataset
from datasets import DatasetDict
from datasets import IterableDataset
from datasets import load_dataset
from datasets import load_from_disk
from datasets import concatenate_datasets
from datasets import interleave_datasets
from datasets import Features
from datasets import Value
from datasets import ClassLabel
from huggingface_hub import login
from huggingface_hub import HfApi
from huggingface_hub import hf_hub_download
from huggingface_hub import snapshot_download
from huggingface_hub import upload_file
from huggingface_hub import upload_folder
from huggingface_hub import create_repo
from evaluate import load
```

## 9.12 PEFT

``` python
from peft import LoraConfig
from peft import AdaLoraConfig
from peft import IA3Config
from peft import PrefixTuningConfig
from peft import PromptTuningConfig
from peft import PromptEncoderConfig
from peft import PeftModel
from peft import PeftConfig
from peft import TaskType
from peft import get_peft_model
from peft import prepare_model_for_kbit_training
from trl import SFTTrainer
from trl import SFTConfig
from trl import DPOTrainer
from trl import DPOConfig
from trl import PPOTrainer
from trl import PPOConfig
from trl import GRPOTrainer
from trl import GRPOConfig
from trl import RewardTrainer
from trl import RewardConfig
from unsloth import FastLanguageModel
from unsloth import FastModel
```

## 9.13 Quantization

``` python
import bitsandbytes as bnb
from bitsandbytes.nn import Linear4bit
from bitsandbytes.nn import Linear8bitLt
from bitsandbytes.optim import Adam8bit
from bitsandbytes.optim import AdamW8bit
from safetensors import safe_open
from safetensors.torch import save_file
from safetensors.torch import load_file
from accelerate import Accelerator
from accelerate import init_empty_weights
from accelerate import load_checkpoint_and_dispatch
from accelerate import infer_auto_device_map
```

## 10.1 LLM APIs

``` python
from openai import OpenAI
from openai import AsyncOpenAI
from openai import AzureOpenAI
from anthropic import Anthropic
from anthropic import AsyncAnthropic
from google import genai
from google.genai import types
from groq import Groq
from mistralai import Mistral
from cohere import ClientV2
import ollama
from ollama import Client
from ollama import AsyncClient
from ollama import chat
from ollama import generate
from ollama import embed
from llama_cpp import Llama
from vllm import LLM
from vllm import SamplingParams
```

## 10.2 Diffusion

``` python
from diffusers import DiffusionPipeline
from diffusers import StableDiffusionPipeline
from diffusers import StableDiffusionXLPipeline
from diffusers import StableDiffusion3Pipeline
from diffusers import StableDiffusionImg2ImgPipeline
from diffusers import StableDiffusionInpaintPipeline
from diffusers import StableDiffusionControlNetPipeline
from diffusers import FluxPipeline
from diffusers import ControlNetModel
from diffusers import AutoencoderKL
from diffusers import UNet2DModel
from diffusers import UNet2DConditionModel
from diffusers import DDPMScheduler
from diffusers import DDIMScheduler
from diffusers import EulerDiscreteScheduler
from diffusers import DPMSolverMultistepScheduler
```

## 11.1 LangChain integrations

``` python
from langchain_openai import ChatOpenAI
from langchain_openai import OpenAI
from langchain_openai import OpenAIEmbeddings
from langchain_openai import AzureChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama
from langchain_ollama import OllamaLLM
from langchain_ollama import OllamaEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_huggingface import HuggingFacePipeline
from langchain_huggingface import HuggingFaceEndpoint
from langchain_huggingface import ChatHuggingFace
```

## 11.2 Loaders

``` python
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.document_loaders import PDFPlumberLoader
from langchain_community.document_loaders import TextLoader
from langchain_community.document_loaders import CSVLoader
from langchain_community.document_loaders import JSONLoader
from langchain_community.document_loaders import DirectoryLoader
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.document_loaders import Docx2txtLoader
from langchain_community.document_loaders import UnstructuredWordDocumentLoader
from langchain_community.document_loaders import UnstructuredExcelLoader
from langchain_community.document_loaders import UnstructuredPowerPointLoader
from langchain_community.document_loaders import WikipediaLoader
from langchain_community.document_loaders import YoutubeLoader
from langchain_core.documents import Document
```

## 11.3 Splitting

``` python
from langchain_text_splitters import CharacterTextSplitter
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_text_splitters import TokenTextSplitter
from langchain_text_splitters import MarkdownTextSplitter
from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_text_splitters import HTMLHeaderTextSplitter
from langchain_text_splitters import PythonCodeTextSplitter
from langchain_text_splitters import SentenceTransformersTokenTextSplitter
from langchain_text_splitters import RecursiveJsonSplitter
```

## 11.4 Prompts

``` python
from langchain_core.prompts import PromptTemplate
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.prompts import FewShotPromptTemplate
from langchain_core.prompts import FewShotChatMessagePromptTemplate
from langchain_core.prompts import MessagesPlaceholder
from langchain_core.messages import HumanMessage
from langchain_core.messages import AIMessage
from langchain_core.messages import SystemMessage
from langchain_core.messages import ToolMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.output_parsers import CommaSeparatedListOutputParser
```

## 11.5 Vector stores

``` python
from langchain_community.vectorstores import FAISS
from langchain_chroma import Chroma
from langchain_pinecone import PineconeVectorStore
from langchain_qdrant import QdrantVectorStore
from langchain_milvus import Milvus
from langchain_weaviate import WeaviateVectorStore
from langchain_postgres import PGVector
from langchain_community.retrievers import BM25Retriever
from langchain_community.retrievers import WikipediaRetriever
from langchain_core.retrievers import BaseRetriever
```

## 11.6 Chains

``` python
from langchain_core.runnables import Runnable
from langchain_core.runnables import RunnableLambda
from langchain_core.runnables import RunnableParallel
from langchain_core.runnables import RunnablePassthrough
from langchain_core.runnables import RunnableSequence
from langchain_core.runnables import RunnableBranch
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_classic.chains import LLMChain
from langchain_classic.chains import RetrievalQA
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains import create_history_aware_retriever
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.retrievers import EnsembleRetriever
from langchain_classic.retrievers import MultiQueryRetriever
from langchain_classic.retrievers import ContextualCompressionRetriever
```

## 12. Vector databases

``` python
import faiss
import chromadb
import hnswlib
from chromadb import PersistentClient
from chromadb import HttpClient
from pinecone import Pinecone
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams
from qdrant_client.models import Distance
from qdrant_client.models import PointStruct
from pymilvus import MilvusClient
from pymilvus import Collection
from pymilvus import connections
from annoy import AnnoyIndex
from elasticsearch import Elasticsearch
from opensearchpy import OpenSearch
from pgvector.sqlalchemy import Vector
import weaviate
import lancedb
```

## 13.1 LangGraph

``` python
from langgraph.graph import StateGraph
from langgraph.graph import MessagesState
from langgraph.graph import START
from langgraph.graph import END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt import tools_condition
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from langgraph.types import interrupt
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_core.tools import BaseTool
from langchain_core.tools import StructuredTool
```

## 13.2 CrewAI

``` python
from crewai import Agent
from crewai import Task
from crewai import Crew
from crewai import Process
from crewai import LLM
from crewai.tools import BaseTool
from crewai_tools import SerperDevTool
from crewai_tools import ScrapeWebsiteTool
from crewai_tools import FileReadTool
from crewai_tools import PDFSearchTool
```

## 13.3 AutoGen

``` python
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.agents import UserProxyAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.teams import SelectorGroupChat
from autogen_agentchat.conditions import TextMentionTermination
from autogen_agentchat.conditions import MaxMessageTermination
from autogen_ext.models.openai import OpenAIChatCompletionClient
```

## 13.4 Agents SDK

``` python
from agents import Agent
from agents import Runner
from agents import function_tool
from agents import handoff
from agents import InputGuardrail
from agents import OutputGuardrail
from agents import GuardrailFunctionOutput
from agents import RunContextWrapper
```

## 13.5 LlamaIndex

``` python
from llama_index.core import VectorStoreIndex
from llama_index.core import SimpleDirectoryReader
from llama_index.core import StorageContext
from llama_index.core import Settings
from llama_index.core import Document
from llama_index.core import PromptTemplate
from llama_index.core import load_index_from_storage
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.llms.ollama import Ollama
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.embeddings.openai import OpenAIEmbedding
```

## 13.6 MCP

``` python
from mcp import ClientSession
from mcp import StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client
from mcp.server.fastmcp import FastMCP
from mcp.types import Tool
from mcp.types import TextContent
from mcp.types import ImageContent
from langchain_mcp_adapters.client import MultiServerMCPClient
```

## 14. Forecasting

``` python
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.holtwinters import SimpleExpSmoothing
from statsmodels.tsa.holtwinters import Holt
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.stattools import kpss
from statsmodels.tsa.stattools import acf
from statsmodels.tsa.stattools import pacf
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.graphics.tsaplots import plot_pacf
from prophet import Prophet
from pmdarima import auto_arima
from darts import TimeSeries
from darts.models import ARIMA
from darts.models import ExponentialSmoothing
from darts.models import RNNModel
from darts.models import NBEATSModel
from darts.models import TFTModel
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA
from statsforecast.models import AutoETS
from neuralforecast import NeuralForecast
from mlforecast import MLForecast
from tsfresh import extract_features
from tsfresh import select_features
```

## 15. Audio

``` python
import librosa
import librosa.display
import whisper
import speech_recognition as sr
import torchaudio
import soundfile as sf
import sounddevice as sd
import pyaudio
import pyttsx3
from faster_whisper import WhisperModel
from gtts import gTTS
from pydub import AudioSegment
from vosk import Model
from vosk import KaldiRecognizer
from pyannote.audio import Pipeline
from librosa.feature import mfcc
from librosa.feature import melspectrogram
from librosa.feature import chroma_stft
from librosa.feature import spectral_centroid
from librosa.feature import zero_crossing_rate
from transformers import WhisperProcessor
from transformers import WhisperForConditionalGeneration
from transformers import Wav2Vec2Processor
from transformers import Wav2Vec2ForCTC
from transformers import SpeechT5Processor
from transformers import SpeechT5ForTextToSpeech
from transformers import SpeechT5HifiGan
```

## 16. Reinforcement learning

``` python
import gymnasium as gym
from gymnasium import Env
from gymnasium.spaces import Box
from gymnasium.spaces import Discrete
from gymnasium.spaces import MultiDiscrete
from stable_baselines3 import PPO
from stable_baselines3 import DQN
from stable_baselines3 import A2C
from stable_baselines3 import SAC
from stable_baselines3 import TD3
from stable_baselines3 import DDPG
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.vec_env import SubprocVecEnv
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.algorithms.dqn import DQNConfig
from ray.rllib.algorithms.sac import SACConfig
import pettingzoo
import torchrl
```

## 17. Graph ML

``` python
import networkx as nx
import igraph as ig
import dgl
import rdflib
from networkx import Graph
from networkx import DiGraph
from networkx import MultiGraph
from networkx import MultiDiGraph
from networkx import shortest_path
from networkx import degree_centrality
from networkx import betweenness_centrality
from networkx import closeness_centrality
from networkx import eigenvector_centrality
from networkx import pagerank
from networkx import connected_components
from networkx.algorithms.community import louvain_communities
from torch_geometric.data import Data
from torch_geometric.data import HeteroData
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv
from torch_geometric.nn import GATConv
from torch_geometric.nn import SAGEConv
from torch_geometric.nn import GINConv
from torch_geometric.nn import global_mean_pool
from dgl.nn import GraphConv
from dgl.nn import GATConv
from pykeen.pipeline import pipeline
```

## 18. Evaluation and security

``` python
from ragas import evaluate
from ragas.metrics import Faithfulness
from ragas.metrics import AnswerRelevancy
from ragas.metrics import ContextPrecision
from ragas.metrics import ContextRecall
from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.metrics import FaithfulnessMetric
from deepeval.metrics import HallucinationMetric
from deepeval.metrics import BiasMetric
from deepeval.metrics import ToxicityMetric
from guardrails import Guard
from llm_guard import scan_prompt
from llm_guard import scan_output
from llm_guard.input_scanners import PromptInjection
from llm_guard.input_scanners import Toxicity
from llm_guard.input_scanners import Secrets
from llm_guard.input_scanners import Anonymize
from art.estimators.classification import SklearnClassifier
from art.estimators.classification import PyTorchClassifier
from art.estimators.classification import TensorFlowV2Classifier
from art.attacks.evasion import FastGradientMethod
from art.attacks.evasion import ProjectedGradientDescent
from art.attacks.inference.membership_inference import MembershipInferenceBlackBox
```

## 19. Deployment

``` python
from flask import Flask
from flask import request
from flask import jsonify
from flask import render_template
from flask import redirect
from flask import url_for
from flask import send_file
from fastapi import FastAPI
from fastapi import UploadFile
from fastapi import File
from fastapi import Form
from fastapi import HTTPException
from fastapi.responses import JSONResponse
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from pydantic import Field
from pydantic import ValidationError
import streamlit as st
import gradio as gr
import uvicorn
import requests
import httpx
import bentoml
from gradio import Interface
from gradio import Blocks
from gradio import ChatInterface
```

## 20. Serialization

``` python
import pickle
import joblib
import json
import dill
import cloudpickle
from pickle import dump
from pickle import load
from joblib import dump
from joblib import load
from joblib import Parallel
from joblib import delayed
from torch import save
from torch import load
from tensorflow.keras.models import load_model
from safetensors.torch import save_file
from safetensors.torch import load_file
```

## 21. MLOps

``` python
import mlflow
import mlflow.sklearn
import mlflow.pytorch
import mlflow.tensorflow
import wandb
import ray
import dvc
from mlflow import start_run
from mlflow import log_param
from mlflow import log_params
from mlflow import log_metric
from mlflow import log_metrics
from mlflow import log_artifact
from mlflow.tracking import MlflowClient
from torch.utils.tensorboard import SummaryWriter
from tensorflow.keras.callbacks import TensorBoard
from airflow import DAG
from prefect import flow
from prefect import task
from feast import FeatureStore
from hydra import main
from omegaconf import OmegaConf
```

## 22. Optimization

``` python
import onnx
import onnxruntime as ort
import tensorrt as trt
import openvino as ov
import deepspeed
import jax
import jax.numpy as jnp
import flax
import optax
from onnxruntime import InferenceSession
from onnxruntime.quantization import quantize_dynamic
from onnxruntime.quantization import quantize_static
from openvino import Core
from openvino import convert_model
from openvino import save_model
from jax import jit
from jax import grad
from jax import vmap
from jax import random
from flax import linen
from accelerate import Accelerator
from flash_attn import flash_attn_func
```

## 23. Utilities

``` python
import os
import sys
import time
import datetime
import logging
import warnings
import argparse
import pathlib
import glob
import shutil
import tempfile
import zipfile
import hashlib
import threading
import multiprocessing
import asyncio
import sqlite3
import sqlalchemy
import psutil
from pathlib import Path
from datetime import datetime
from datetime import timedelta
from dotenv import load_dotenv
from tqdm import tqdm
from tqdm.auto import tqdm
from functools import lru_cache
from functools import partial
from itertools import combinations
from itertools import permutations
from itertools import product
from itertools import chain
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import ProcessPoolExecutor
from typing import List
from typing import Dict
from typing import Tuple
from typing import Optional
from typing import Union
from typing import Any
from typing import TypedDict
from typing import Annotated
from dataclasses import dataclass
```

## Reference

[Official Scikit-learn API documentation](https://scikit-learn.org/stable/api/index.html)
