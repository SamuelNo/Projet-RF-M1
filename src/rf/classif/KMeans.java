package rf.classif;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Random;

import rf.donnees.Echantillon;
import rf.eval.MatriceConfusion;
import rf.outils.Distance;

// Approche des nuees dynamiques / k-means (non supervise)
public class KMeans {

    private final int k;
    private final int maxIter;
    private final Distance distance;
    private double[][] centroides;
    private int[] affectations;
    private double inertie; // somme des erreurs quadratiques (SSE)

    public KMeans(int k, int maxIter, Distance distance) {
        this.k = k;
        this.maxIter = maxIter;
        this.distance = distance;
    }

    // Lance k-means plusieurs fois et conserve la partition d'inertie minimale (evite les mauvais minima locaux)
    public void entrainerMultiStart(List<Echantillon> donnees, int nbEssais, long graineBase) {
        double meilleureInertie = Double.POSITIVE_INFINITY;
        double[][] meilleursCentres = null;
        int[] meilleuresAffectations = null;

        for (int essai = 0; essai < nbEssais; essai++) {
            entrainer(donnees, graineBase + essai * 31L);
            if (this.inertie < meilleureInertie) {
                meilleureInertie = this.inertie;
                meilleursCentres = copierMatrice(this.centroides);
                meilleuresAffectations = this.affectations.clone();
            }
        }
        this.inertie = meilleureInertie;
        this.centroides = meilleursCentres;
        this.affectations = meilleuresAffectations;
    }

    public void entrainer(List<Echantillon> donnees, long graine) {
        int n = donnees.size();
        int d = donnees.get(0).dimension();
        centroides = new double[k][d];
        affectations = new int[n];
        Arrays.fill(affectations, -1);

        // 1. Initialisation : tirage aleatoire de k echantillons distincts comme centres initiaux
        List<Integer> indices = new ArrayList<>();
        for (int i = 0; i < n; i++) indices.add(i);
        Collections.shuffle(indices, new Random(graine));
        for (int c = 0; c < k; c++) {
            centroides[c] = donnees.get(indices.get(c)).getValeurs().clone();
        }

        boolean change = true;
        int iter = 0;
        while (change && iter < maxIter) {
            change = false;
            iter++;

            // 2. Affectation de chaque vecteur au centroide le plus proche
            for (int i = 0; i < n; i++) {
                int meilleurCluster = clusterPlusProche(donnees.get(i).getValeurs());
                if (affectations[i] != meilleurCluster) {
                    affectations[i] = meilleurCluster;
                    change = true;
                }
            }

            // 3. Mise a jour des centroides (moyenne arithmetique des points du cluster)
            double[][] sommes = new double[k][d];
            int[] comptes = new int[k];
            for (int i = 0; i < n; i++) {
                int c = affectations[i];
                comptes[c]++;
                double[] vals = donnees.get(i).getValeurs();
                for (int j = 0; j < d; j++) sommes[c][j] += vals[j];
            }

            Random rng = new Random(graine + iter);
            for (int c = 0; c < k; c++) {
                if (comptes[c] > 0) {
                    for (int j = 0; j < d; j++) centroides[c][j] = sommes[c][j] / comptes[c];
                } else {
                    // Cluster vide : reinitialisation sur un point aleatoire
                    centroides[c] = donnees.get(rng.nextInt(n)).getValeurs().clone();
                }
            }
        }

        // Calcul de l'erreur quadratique totale (SSE) definie dans l'annexe
        inertie = 0;
        for (int i = 0; i < n; i++) {
            double dist = distance.calculer(donnees.get(i).getValeurs(), centroides[affectations[i]]);
            inertie += dist * dist;
        }
    }

    private int clusterPlusProche(double[] x) {
        int best = 0;
        double minD = Double.POSITIVE_INFINITY;
        for (int c = 0; c < k; c++) {
            double d = distance.calculer(x, centroides[c]);
            if (d < minD) {
                minD = d;
                best = c;
            }
        }
        return best;
    }

    // Evalue le clustering en associant chaque cluster a sa classe majoritaire (purete / matrice de confusion)
    public MatriceConfusion evaluer(List<Echantillon> donnees, int nbClasses) {
        int[][] table = new int[k][nbClasses];
        for (int i = 0; i < donnees.size(); i++) {
            table[affectations[i]][donnees.get(i).getClasse() - 1]++;
        }

        int[] clusterVersClasse = new int[k];
        for (int c = 0; c < k; c++) {
            int bestClasse = 1;
            int maxCount = -1;
            for (int cl = 0; cl < nbClasses; cl++) {
                if (table[c][cl] > maxCount) {
                    maxCount = table[c][cl];
                    bestClasse = cl + 1;
                }
            }
            clusterVersClasse[c] = bestClasse;
        }

        MatriceConfusion mc = new MatriceConfusion(nbClasses);
        for (int i = 0; i < donnees.size(); i++) {
            mc.ajouter(donnees.get(i).getClasse(), clusterVersClasse[affectations[i]]);
        }
        return mc;
    }

    public double getInertie() {
        return inertie;
    }

    private static double[][] copierMatrice(double[][] src) {
        double[][] dst = new double[src.length][];
        for (int i = 0; i < src.length; i++) dst[i] = src[i].clone();
        return dst;
    }
}