package rf;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import rf.classif.KMeans;
import rf.classif.Knn;
import rf.classif.VoteMajoritaire;
import rf.donnees.Echantillon;
import rf.donnees.LecteurBase;
import rf.eval.CourbePR;
import rf.eval.Decoupage;
import rf.eval.MatriceConfusion;
import rf.outils.Distance;
import rf.outils.Normalisation;

public class Main {

    static final long GRAINE = 42;

    public static void main(String[] args) throws Exception {
        if (args.length < 2) {
            usage();
            return;
        }
        String dossier = args[0];
        String cmd = args[1];

        switch (cmd) {
            case "lire":
                lire(dossier, nbClasses(args, 2));
                break;
            case "knn":
                if (args.length < 6) {
                    usage();
                    return;
                }
                MatriceConfusion mc = evaluerKnn(dossier, args[2], Integer.parseInt(args[3]),
                        Distance.depuis(args[4]), args[5], nbClasses(args, 6), aOption(args, "--norm"));
                mc.afficher();
                break;
            case "pr":
                courbesPR(dossier, nbClasses(args, 2), aOption(args, "--norm"));
                break;
            case "etude-k":
                etudeK(dossier, args.length > 2 ? args[2] : "loo", nbClasses(args, 3), aOption(args, "--norm"));
                break;
            case "kmeans":
                if (args.length < 4) {
                    usage();
                    return;
                }
                evaluerKMeans(dossier, args[2], Distance.depuis(args[3]), nbClasses(args, 4), aOption(args, "--norm"));
                break;
            case "vote":
                if (args.length < 5) {
                    usage();
                    return;
                }
                MatriceConfusion mcVote = evaluerVote(dossier, Integer.parseInt(args[2]),
                        Distance.depuis(args[3]), args[4], nbClasses(args, 5), aOption(args, "--norm"), null);
                mcVote.afficher();
                break;
            case "pr-vote":
                courbesPRVote(dossier, nbClasses(args, 2), aOption(args, "--norm"));
                break;
            case "comparaison-vote":
                comparaisonVote(dossier, args.length > 2 ? args[2] : "loo", aOption(args, "--norm"));
                break;
            default:
                usage();
        }
    }

    static void usage() {
        System.out.println("java -cp bin rf.Main <dossier> lire [nbClasses]");
        System.out.println("java -cp bin rf.Main <dossier> knn <ART|ZRK|GFD|YNG|SA> <k> <l1|l2|l3|linf> <loo|holdout:0.5|kfold:4> [nbClasses] [--norm]");
        System.out.println("java -cp bin rf.Main <dossier> etude-k [protocole] [nbClasses] [--norm]");
        System.out.println("java -cp bin rf.Main <dossier> pr [nbClasses] [--norm]");
        System.out.println("java -cp bin rf.Main <dossier> kmeans <ART|ZRK|GFD|YNG|SA|ALL> <l1|l2> [nbClasses] [--norm]");
        System.out.println("java -cp bin rf.Main <dossier> vote <k> <l1|l2|l3|linf> <loo|holdout:0.5|kfold:4> [nbClasses] [--norm]");
        System.out.println("java -cp bin rf.Main <dossier> pr-vote [nbClasses] [--norm]");
        System.out.println("java -cp bin rf.Main <dossier> comparaison-vote [protocole] [--norm]");
    }

    static int nbClasses(String[] args, int i) {
        if (args.length > i && !args[i].startsWith("--")) return Integer.parseInt(args[i]);
        return 6;
    }

    static boolean aOption(String[] args, String opt) {
        for (String a : args) if (a.equals(opt)) return true;
        return false;
    }

    static void lire(String dossier, int nbClasses) throws Exception {
        for (String m : LecteurBase.METHODES) {
            try {
                List<Echantillon> base = LecteurBase.charger(dossier, m, nbClasses);
                System.out.printf("%-4s %3d echantillons, dimension %d, premier : %s%n",
                        m, base.size(), base.get(0).dimension(), base.get(0));
            } catch (Exception e) {
                System.out.printf("%-4s erreur : %s%n", m, e.getMessage());
            }
        }
    }

    public static MatriceConfusion evaluerKnn(String dossier, String methode, int k, Distance d,
                                              String protocole, int nbClasses, boolean norm) throws Exception {
        return evaluerKnn(dossier, methode, k, d, protocole, nbClasses, norm, null);
    }

    public static MatriceConfusion evaluerKnn(String dossier, String methode, int k, Distance d,
                                              String protocole, int nbClasses, boolean norm,
                                              CourbePR pr) throws Exception {
        List<Echantillon> base = LecteurBase.charger(dossier, methode, nbClasses);
        MatriceConfusion mc = new MatriceConfusion(nbClasses);

        for (Decoupage.Pli pli : Decoupage.depuis(protocole, base, GRAINE)) {
            List<Echantillon> app = pli.app;
            List<Echantillon> test = pli.test;
            if (norm) {
                Normalisation n = new Normalisation();
                n.ajuster(app);
                app = n.appliquer(app);
                test = n.appliquer(test);
            }
            Knn knn = new Knn(k, d);
            knn.entrainer(app);
            for (Echantillon e : test) {
                mc.ajouter(e.getClasse(), knn.predire(e, nbClasses));
                if (pr != null) pr.ajouter(e.getClasse(), knn.scores(e, nbClasses));
            }
        }
        return mc;
    }

    static void courbesPR(String dossier, int nbClasses, boolean norm) throws Exception {
        List<String> noms = new ArrayList<>();
        List<CourbePR> courbes = new ArrayList<>();
        System.out.printf("knn k=12, l1, loo, %d classes%s%n", nbClasses, norm ? ", normalise" : "");
        System.out.println("meth  auc moyenne   auc par classe");
        for (String m : LecteurBase.METHODES) {
            CourbePR pr = new CourbePR(nbClasses);
            evaluerKnn(dossier, m, 12, Distance.MANHATTAN, "loo", nbClasses, norm, pr);
            StringBuilder sb = new StringBuilder();
            for (int c = 1; c <= nbClasses; c++) sb.append(String.format(" %.3f", pr.auc(c)));
            System.out.printf("%-4s  %.3f        %s%n", m, pr.aucMoyenne(), sb);
            noms.add(m);
            courbes.add(pr);
        }
        String fichier = "resultats/pr_knn_" + nbClasses + "classes" + (norm ? "_norm" : "") + ".csv";
        CourbePR.ecrireCsv(fichier, noms, courbes);
        System.out.println("courbes moyennes ecrites dans " + fichier);
    }

    static void etudeK(String dossier, String protocole, int nbClasses, boolean norm) throws Exception {
        int[] ks = {1, 3, 5, 7, 9, 11};
        System.out.printf("protocole %s, %d classes%s%n", protocole, nbClasses, norm ? ", normalise" : "");
        for (Distance d : new Distance[]{Distance.MANHATTAN, Distance.EUCLIDIENNE}) {
            System.out.println("\ndistance " + d.name().toLowerCase());
            StringBuilder entete = new StringBuilder("meth ");
            for (int k : ks) entete.append(String.format("  k=%-4d", k));
            System.out.println(entete);
            for (String m : LecteurBase.METHODES) {
                List<String> cases = new ArrayList<>();
                for (int k : ks) {
                    try {
                        double t = evaluerKnn(dossier, m, k, d, protocole, nbClasses, norm).tauxReconnaissance();
                        cases.add(String.format("%6.1f", 100 * t));
                    } catch (Exception e) {
                        cases.add("    --");
                    }
                }
                System.out.printf("%-4s %s%n", m, String.join("  ", cases));
            }
        }
    }

    // --- NOUVELLES METHODES : K-MEANS (2.b) & VOTE MAJORITAIRE (2.c + 4.b) ---

    static void evaluerKMeans(String dossier, String methode, Distance d, int nbClasses, boolean norm) throws Exception {
        String[] cibles = methode.equalsIgnoreCase("ALL") ? LecteurBase.METHODES : new String[]{methode.toUpperCase()};
        for (String m : cibles) {
            System.out.printf("=== K-Means (k=%d, %s, %d classes%s) - Methode %s ===%n",
                    nbClasses, d.name().toLowerCase(), nbClasses, norm ? ", normalise" : "", m);
            List<Echantillon> base = LecteurBase.charger(dossier, m, nbClasses);
            if (norm) {
                Normalisation n = new Normalisation();
                n.ajuster(base);
                base = n.appliquer(base);
            }
            KMeans km = new KMeans(nbClasses, 100, d);
            km.entrainerMultiStart(base, 20, GRAINE);
            System.out.printf("Inertie intra-classe (SSE) : %.4f%n", km.getInertie());
            MatriceConfusion mc = km.evaluer(base, nbClasses);
            mc.afficher();
            System.out.println();
        }
    }

    public static MatriceConfusion evaluerVote(String dossier, int k, Distance d,
                                               String protocole, int nbClasses, boolean norm,
                                               CourbePR pr) throws Exception {
        // Chargement aligne des 5 bases (LecteurBase trie deja par classe puis numero)
        Map<String, List<Echantillon>> bases = new LinkedHashMap<>();
        for (String m : LecteurBase.METHODES) {
            bases.put(m, LecteurBase.charger(dossier, m, nbClasses));
        }

        // On genere les plis sur une base de reference pour garantir exactement les memes index train/test
        List<Echantillon> ref = bases.get(LecteurBase.METHODES[0]);
        List<Decoupage.Pli> plisRef = Decoupage.depuis(protocole, ref, GRAINE);

        MatriceConfusion mc = new MatriceConfusion(nbClasses);

        for (Decoupage.Pli pliRef : plisRef) {
            Map<String, List<Echantillon>> appParMethode = new LinkedHashMap<>();
            Map<String, List<Echantillon>> testParMethode = new LinkedHashMap<>();

            for (String m : LecteurBase.METHODES) {
                List<Echantillon> b = bases.get(m);
                List<Echantillon> app = extraireCorrespondants(b, pliRef.app);
                List<Echantillon> test = extraireCorrespondants(b, pliRef.test);

                if (norm) {
                    Normalisation n = new Normalisation();
                    n.ajuster(app);
                    app = n.appliquer(app);
                    test = n.appliquer(test);
                }
                appParMethode.put(m, app);
                testParMethode.put(m, test);
            }

            VoteMajoritaire vote = new VoteMajoritaire(k, d);
            vote.entrainer(appParMethode);

            int nbTest = pliRef.test.size();
            for (int i = 0; i < nbTest; i++) {
                Map<String, Echantillon> echantillon5Vues = new LinkedHashMap<>();
                for (String m : LecteurBase.METHODES) {
                    echantillon5Vues.put(m, testParMethode.get(m).get(i));
                }
                int vraieClasse = pliRef.test.get(i).getClasse();
                mc.ajouter(vraieClasse, vote.predire(echantillon5Vues, nbClasses));
                if (pr != null) {
                    pr.ajouter(vraieClasse, vote.scores(echantillon5Vues, nbClasses));
                }
            }
        }
        return mc;
    }

    private static List<Echantillon> extraireCorrespondants(List<Echantillon> base, List<Echantillon> cible) {
        List<Echantillon> res = new ArrayList<>(cible.size());
        for (Echantillon c : cible) {
            for (Echantillon e : base) {
                if (e.getClasse() == c.getClasse() && e.getNumero() == c.getNumero()) {
                    res.add(e);
                    break;
                }
            }
        }
        return res;
    }

    // Courbes PR avec k=12 pour les 5 methodes + le Vote Majoritaire (pour tracer la 6e courbe avec tracer_pr.py)
    static void courbesPRVote(String dossier, int nbClasses, boolean norm) throws Exception {
        List<String> noms = new ArrayList<>();
        List<CourbePR> courbes = new ArrayList<>();
        System.out.printf("PR k=12, l1, loo, %d classes%s (5 methodes + VOTE)%n", nbClasses, norm ? ", normalise" : "");
        System.out.println("meth  auc moyenne   auc par classe");

        for (String m : LecteurBase.METHODES) {
            CourbePR pr = new CourbePR(nbClasses);
            evaluerKnn(dossier, m, 12, Distance.MANHATTAN, "loo", nbClasses, norm, pr);
            afficherLigneAuc(m, pr, nbClasses);
            noms.add(m);
            courbes.add(pr);
        }

        CourbePR prVote = new CourbePR(nbClasses);
        evaluerVote(dossier, 12, Distance.MANHATTAN, "loo", nbClasses, norm, prVote);
        afficherLigneAuc("VOTE", prVote, nbClasses);
        noms.add("VOTE");
        courbes.add(prVote);

        String fichier = "resultats/pr_vote_" + nbClasses + "classes" + (norm ? "_norm" : "") + ".csv";
        CourbePR.ecrireCsv(fichier, noms, courbes);
        System.out.println("courbes moyennes (avec VOTE) ecrites dans " + fichier);
    }

    private static void afficherLigneAuc(String nom, CourbePR pr, int nbClasses) {
        StringBuilder sb = new StringBuilder();
        for (int c = 1; c <= nbClasses; c++) sb.append(String.format(" %.3f", pr.auc(c)));
        System.out.printf("%-4s  %.3f        %s%n", nom, pr.aucMoyenne(), sb);
    }

    // Etape 4.b : comparaison 6, 12 et 18 classes pour le vote majoritaire
    static void comparaisonVote(String dossier, String protocole, boolean norm) throws Exception {
        int[] nbClassesListe = {6, 12, 18};
        int[] ks = {1, 3, 5};
        System.out.printf("=== Comparaison Vote Majoritaire (protocole %s%s) ===%n",
                protocole, norm ? ", normalise" : "");

        for (Distance d : new Distance[]{Distance.MANHATTAN, Distance.EUCLIDIENNE}) {
            System.out.println("\nDistance " + d.name().toLowerCase());
            System.out.println("Classes   k=1 (Reco / F1)    k=3 (Reco / F1)    k=5 (Reco / F1)");
            for (int nbC : nbClassesListe) {
                StringBuilder ligne = new StringBuilder(String.format("%-9d", nbC));
                for (int k : ks) {
                    MatriceConfusion mc = evaluerVote(dossier, k, d, protocole, nbC, norm, null);
                    ligne.append(String.format(" %5.1f%% / %.3f     ",
                            100 * mc.tauxReconnaissance(), mc.fMesureMoyenne()));
                }
                System.out.println(ligne);
            }
        }
    }
}