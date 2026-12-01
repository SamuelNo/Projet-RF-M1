package rf.classif;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import rf.donnees.Echantillon;
import rf.donnees.LecteurBase;
import rf.outils.Distance;

// Fusion supervisee par vote majoritaire sur les 5 methodes (ART, ZRK, GFD, YNG, SA)
public class VoteMajoritaire {

    private final int k;
    private final Distance distance;
    private final Map<String, Knn> classifieurs = new LinkedHashMap<>();

    public VoteMajoritaire(int k, Distance distance) {
        this.k = k;
        this.distance = distance;
    }

    // Entraine un k-NN par methode sur les memes indices d'apprentissage
    public void entrainer(Map<String, List<Echantillon>> basesApp) {
        classifieurs.clear();
        for (String m : LecteurBase.METHODES) {
            Knn knn = new Knn(k, distance);
            knn.entrainer(basesApp.get(m));
            classifieurs.put(m, knn);
        }
    }

    // Somme normalisee des scores k-NN sur les 5 methodes (compatible avec CourbePR)
    public double[] scores(Map<String, Echantillon> echantillonParMethode, int nbClasses) {
        double[] total = new double[nbClasses];
        int nbMethodes = classifieurs.size();
        for (String m : classifieurs.keySet()) {
            double[] s = classifieurs.get(m).scores(echantillonParMethode.get(m), nbClasses);
            for (int c = 0; c < nbClasses; c++) {
                total[c] += s[c] / nbMethodes;
            }
        }
        return total;
    }

    // Vote majoritaire pur : chaque methode (ART, ZRK, GFD, YNG, SA) donne 1 voix a sa classe predite
    // En cas d'egalite (ex. 2-2-1), departage par la somme des scores k-NN (confiance cumulee)
    public int predire(Map<String, Echantillon> echantillonParMethode, int nbClasses) {
        int[] votes = new int[nbClasses];
        for (String m : classifieurs.keySet()) {
            int classePredite = classifieurs.get(m).predire(echantillonParMethode.get(m), nbClasses);
            votes[classePredite - 1]++;
        }

        int maxVotes = 0;
        for (int v : votes) maxVotes = Math.max(maxVotes, v);

        double[] scoresCombines = scores(echantillonParMethode, nbClasses);
        int meilleureClasse = 1;
        double meilleurScore = -1;
        for (int c = 0; c < nbClasses; c++) {
            if (votes[c] == maxVotes && scoresCombines[c] > meilleurScore) {
                meilleurScore = scoresCombines[c];
                meilleureClasse = c + 1;
            }
        }
        return meilleureClasse;
    }
}