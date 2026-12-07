/*---------------------------------------------------------------------------
 *
 *	ExaDiS
 *
 *	Tushar Jogi, Ethan Edmunds
 *	t.jogi@mpi-susmat.de
 *  eledmunds1@sheffield.ac.uk
 *
 *-------------------------------------------------------------------------*/

#pragma once
#ifndef EXADIS_MOBILITY_BCCPO_H
#define EXADIS_MOBILITY_BCCPO_H

#include <cmath>
#include <limits>
#include "mobility.h"

namespace ExaDiS {

/*---------------------------------------------------------------------------
 *
 *    Class:        MobilityBCCPo
 *
 *-------------------------------------------------------------------------*/
struct MobilityBCCPo
{
    const bool non_linear = true;
    double Beclimbj;
    double BscrewReference2, Beclimb2;
    double Bline, BlmBecl;
    double edgeMobility, screwPhononMobility, temperature;
    double activationEnthalpy, barrierExponentP, barrierExponentQ, transitionTemperature;
    double kinkDrag, peierlsStressScale, a1, a2, a3;
    double vmax, vscale;
    double smoothingWidth;
    double useSeriesDrag;
    double Fedge, Fscrew;
    
    struct Params {
        // Positive Medge and Mscrew override the corresponding phonon drag law.
        double Medge = -1.0, Mscrew = -1.0, Mclimb = -1.0;
        // Po et al. (2016), Table 2 tungsten defaults.
        // B0e and B0s are drag intercepts (Pa s), B1e and B1s are slopes (Pa s/K).
        double B0e = 4.26e-4, B1e = 8.7e-7;
        double B0s = 9.8e-4, B1s = 0.0;
        // Required activation barrier inputs. H0 is in eV and T0 is in K.
        double H0 = -1.0, p = -1.0, q = -1.0, T0 = -1.0;
        // Required Po fit inputs. Bk is in Pa s, taup is in Pa, and a0-a3 are dimensionless.
        double Bk = -1.0, taup = -1.0, a0 = -1.0;
        double a1 = std::numeric_limits<double>::quiet_NaN();
        double a2 = std::numeric_limits<double>::quiet_NaN();
        double a3 = std::numeric_limits<double>::quiet_NaN();
        double Fedge = 0.0, Fscrew = 0.0;
        double tempK = 300.0;
        double vmax = -1.0;
        // Width of the sigmoid between kink-pair and phonon regimes (eV). 0 = sharp switch
        double dGs = 0.0;
        // Hold drag for screw dislocations in series
        double seriesDrag = 0.0;
        Params() = default;
        Params(double _Medge, double _Mscrew, double _Mclimb, double _vmax=-1.0) {
            Medge = _Medge;
            Mscrew = _Mscrew;
            Mclimb = _Mclimb;
            vmax = _vmax;
        }
        Params(Dict paramslist) {
            for (auto const& [key, val] : paramslist) {
                std::string name = dict::get_key(key);
                if      (name == "Medge") Medge = dict::get_val<double>(val);
                else if (name == "Mscrew") Mscrew = dict::get_val<double>(val);
                else if (name == "B0e") B0e = dict::get_val<double>(val);
                else if (name == "B1e") B1e = dict::get_val<double>(val);
                else if (name == "B0s") B0s = dict::get_val<double>(val);
                else if (name == "B1s") B1s = dict::get_val<double>(val);
                else if (name == "H0") H0 = dict::get_val<double>(val);
                else if (name == "p") p = dict::get_val<double>(val);
                else if (name == "q") q = dict::get_val<double>(val);
                else if (name == "T0") T0 = dict::get_val<double>(val);
                else if (name == "Bk") Bk = dict::get_val<double>(val);
                else if (name == "taup") taup = dict::get_val<double>(val);
                else if (name == "a0") a0 = dict::get_val<double>(val);
                else if (name == "a1") a1 = dict::get_val<double>(val);
                else if (name == "a2") a2 = dict::get_val<double>(val);
                else if (name == "a3") a3 = dict::get_val<double>(val);
                else if (name == "Mclimb") Mclimb = dict::get_val<double>(val);
                else if (name == "Fedge") Fedge = dict::get_val<double>(val);
                else if (name == "Fscrew") Fscrew = dict::get_val<double>(val);
                else if (name == "tempK") tempK = dict::get_val<double>(val);
                else if (name == "vmax") vmax = dict::get_val<double>(val);
                else if (name == "dGs") dGs = dict::get_val<double>(val);
                else if (name == "seriesDrag") seriesDrag = dict::get_val<double>(val);
                else ExaDiS_fatal("Error: unknown MobilityBCCPo input parameter '%s'\n", name.c_str());
            }
        }
    };
    
    MobilityBCCPo(System* system, Params& params)
    {
        if (system->crystal.type != BCC_CRYSTAL)
            ExaDiS_fatal("Error: MobilityBCCPo() must be used with BCC crystal type\n");
            
        if (!(params.Medge == -1.0 || (params.Medge > 0.0 && std::isfinite(params.Medge))) ||
            !(params.Mscrew == -1.0 || (params.Mscrew > 0.0 && std::isfinite(params.Mscrew))) ||
            !(params.Mclimb > 0.0 && std::isfinite(params.Mclimb)) ||
            !(params.tempK > 0.0 && std::isfinite(params.tempK)) ||
            params.Fedge < 0 || params.Fscrew < 0.0)
            ExaDiS_fatal("Error: invalid or missing MobilityBCCPo input parameter values\n");
        if (!(params.H0 >= 0.0 && std::isfinite(params.H0)) ||
            !(params.p > 0.0 && std::isfinite(params.p)) ||
            !(params.q > 0.0 && std::isfinite(params.q)) ||
            !(params.T0 > 0.0 && std::isfinite(params.T0)))
            ExaDiS_fatal("Error: MobilityBCCPo requires activation parameters H0 >= 0 (eV), p > 0, q > 0, and T0 > 0 (K)\n");
        if (!(params.Bk > 0.0 && std::isfinite(params.Bk)))
            ExaDiS_fatal("Error: MobilityBCCPo requires a positive finite Bk (Pa s)\n");
        const double stressScale = params.a0 * params.taup;
        if (!(params.taup > 0.0 && params.a0 > 0.0 &&
              stressScale > 0.0 && std::isfinite(stressScale)) ||
            !std::isfinite(params.a1) || !std::isfinite(params.a2) || !std::isfinite(params.a3))
            ExaDiS_fatal("Error: MobilityBCCPo requires positive taup (Pa) and a0, and finite a1, a2, a3\n");
        
        // Smoothing width
        smoothingWidth = params.dGs;
        if (!(params.dGs >= 0.0 && std::isfinite(params.dGs)))
            ExaDiS_fatal("Error: MobilityBCCPo requires dGs >= 0 (eV)\n");
        
        // Series drag
        if (params.seriesDrag != 0.0 && params.seriesDrag != 1.0)
            ExaDiS_fatal("Error: MobilityBCCPo requires seriesDrag = 0 or 1\n");
            useSeriesDrag = (params.seriesDrag == 1.0);
        if (useSeriesDrag && smoothingWidth > 0.0)
            ExaDiS_fatal("Error: MobilityBCCPo cannot use both dGs and seriesDrag\n");

        temperature = params.tempK;
        activationEnthalpy = params.H0;
        barrierExponentP = params.p;
        barrierExponentQ = params.q;
        transitionTemperature = params.T0;
        kinkDrag = params.Bk;
        peierlsStressScale = stressScale;
        a1 = params.a1;
        a2 = params.a2;
        a3 = params.a3;
        const double edgeDrag = params.Medge > 0.0 ? 1.0 / params.Medge :
                                                    params.B0e + params.B1e * temperature;
        const double screwReferenceDrag = params.Mscrew > 0.0 ? 1.0 / params.Mscrew :
                                                               params.B0s + params.B1s * temperature;
        if (!(edgeDrag > 0.0 && std::isfinite(edgeDrag)) ||
            !(screwReferenceDrag > 0.0 && std::isfinite(screwReferenceDrag)))
            ExaDiS_fatal("Error: MobilityBCCPo phonon drag must be positive and finite at tempK\n");
        edgeMobility = 1.0 / edgeDrag;
        screwPhononMobility = 1.0 / screwReferenceDrag;
        Beclimbj = 1.0 / params.Mclimb;
        vmax    = params.vmax;
        vscale  = system->params.burgmag; //vscale (convert factor from m/s)
        Fedge   = params.Fedge;
        Fscrew  = params.Fscrew;
        
        BscrewReference2 = screwReferenceDrag * screwReferenceDrag;
        Beclimb2   = Beclimbj * Beclimbj;
        Bline      = 1.0e-2 * MIN(screwReferenceDrag, edgeDrag);
        BlmBecl    = Bline - Beclimbj;
    }

    KOKKOS_INLINE_FUNCTION
    double screw_mobility(double theta, double length) const
    {

        const bool smooth = smoothingWidth > 0.0;
        const bool sharp = !smooth && !useSeriesDrag;
        if (activationEnthalpy == 0.0 || (sharp && theta >= 1.0)) return screwPhononMobility;

        // Eq. 25. Beyond the Peierls threshold the barrier is already inactive.
        const double deltaG = activationEnthalpy *
            (pow(1.0 - pow(fmin(theta, 1.0), barrierExponentP), barrierExponentQ) -
             temperature / transitionTemperature);
        if (sharp && deltaG <= 0.0) return screwPhononMobility;

        // Eqs. 35-36, before smoothing. Geometry is in units of the Burgers magnitude.
        const double a = 2.0 / sqrt(3.0);
        const double h = a * sqrt(2.0 / 3.0);
        const double y = exp( -fmax(deltaG, 0.0) / (2.0 * 8.617333262e-5 * temperature));
        const double kinkMobility = (2.0 * h / a) * y * y / (kinkDrag * (2.0 * a / length + y));
        
        if (useSeriesDrag)
            return kinkMobility * screwPhononMobility / (kinkMobility + screwPhononMobility);
        if (!smooth) return kinkMobility;

        // Sigmoid weight: 1 well inside the kink-pair regime, 0 well inside phonon drag
        const double w = 1.0 / (1.0 + exp(-deltaG / smoothingWidth));
        return w * kinkMobility + (1.0 - w) * screwPhononMobility;
    }

    KOKKOS_INLINE_FUNCTION
    double stress_ratio(System* system, const Vec3& burg, const Vec3& plane) const
    {
        // The mobility interface supplies the applied tensor. Internal stresses enter the nodal force.
        const Mat33& stress = system->extstress;
        auto& crystal = system->crystal;
        const int burgIndex = crystal.identify_closest_Burgers_index(burg);
        // Use the reference Burgers orientation so both endpoints evaluate the same ratio.
        const Vec3 slip = crystal.R * crystal.ref_burgs(burgIndex);
        Vec3 normal;
        double best = -1.0;
        for (int j = 0; j < 3; ++j) {
            const Vec3 candidate = crystal.R * crystal.ref_planes(crystal.burg_start_plane(burgIndex) + j);
            // Select the nearest {110} plane, or the largest glide stress if no plane is available.
            const double score = plane.norm2() > 0.0 ? fabs(dot(candidate, plane)) :
                                                      fabs(dot(slip, stress * candidate));
            if (score > best) {
                best = score;
                normal = candidate;
            }
        }

        // Eqs. 28 and 40. The second plane is 60 degrees around the slip direction.
        const Vec3 adjacent = 0.5 * normal + (sqrt(3.0) / 2.0) * cross(slip, normal);
        const Vec3 traction1 = stress * normal;
        const Vec3 traction2 = stress * adjacent;
        const double glide = fabs(dot(slip, traction1) + a1 * dot(slip, traction2));
        if (glide == 0.0) return 0.0;
        const double x = (a2 * dot(cross(normal, slip), traction1) +
                          a3 * dot(cross(adjacent, slip), traction2)) / peierlsStressScale;
        const double e = exp(-2.0 * fabs(x));
        const double correction = 2.0 * (x > 0.0 ? e : 1.0) / (1.0 + e);
        const double critical = peierlsStressScale * correction;
        return glide >= critical ? 1.0 : glide / critical;
    }
    
    template<class N>
    KOKKOS_INLINE_FUNCTION
    Vec3 node_velocity(System* system, N* net, const int& i, const Vec3& fi)
    {
        auto nodes = net->get_nodes();
        auto segs = net->get_segs();
        auto conn = net->get_conn();
        auto cell = net->cell;
        
        Vec3 vi(0.0);
        
        if (conn[i].num >= 2 && nodes[i].constraint != PINNED_NODE) {
            
            int linejunc = 0;
            Vec3 tjunc(0.0);
            
            if (system->params.split3node) {
                
                int binaryjunc = 0;
                int planarjunc = 0;
                binaryjunc = BCC_binary_junction_node(system, net, i, tjunc, &planarjunc);                
                binaryjunc = (binaryjunc > -1);

                if (binaryjunc) {
                    if (planarjunc) {
                        linejunc = 1;
                    } else {
                        int unzipping = (dot(fi, tjunc) > 0.0);
                        // If the node is unzipping the junction and we are
                        // not treating unzipping as a purely topological
                        // operation, then orthogonalize the climb direction
                        if (unzipping) linejunc = 1;
                    }
                }
            }

            double eps = 1e-12;
            Mat33 Btotal = Mat33().zero();
            double FricForce = 0.0;

            // Build drag matrix
            Vec3 r1 = nodes[i].pos;
            int numNonZeroLenSegs = 0;
            for (int j = 0; j < conn[i].num; j++) {

                int k = conn[i].node[j];
                int s = conn[i].seg[j];
                int order = conn[i].order[j];

                Vec3 burg = order*segs[s].burg;
                double bMag = burg.norm();
                if (bMag < eps) continue;

                Vec3 r2 = cell.pbc_position(r1, nodes[k].pos);
                
                Vec3 dr = r2-r1;
                double mag = dr.norm();
                if (mag < eps) continue;
                numNonZeroLenSegs++;

                double halfMag = 0.5 * mag;
                double invMag  = 1.0 / mag;
                dr = invMag * dr;

                double dangle = fmin(1.0, fabs(dot(dr, burg)) / bMag);
                double costheta2 = dangle * dangle;
                
                if (bMag > 1.0+eps) {
                    // [0 0 1] arms don't move as readily as other arms, so must be
                    // handled specially.
                    
                    // The junction node move along the junction line freely
                    // No drag on the junction line
                    if (linejunc == 1) {
                        Btotal[0][0] += halfMag * Bline;
                        Btotal[1][1] += halfMag * Bline;
                        Btotal[2][2] += halfMag * Bline;
                        continue;
                    }
                    
                    if (conn[i].num == 2) {
                        Btotal[0][0] += halfMag * Beclimbj;
                        Btotal[1][1] += halfMag * Beclimbj;
                        Btotal[2][2] += halfMag * Beclimbj;
                    } else {
                        Btotal[0][0] += halfMag * (dr.x*dr.x * BlmBecl + Beclimbj);
                        Btotal[0][1] += halfMag * (dr.x*dr.y * BlmBecl);
                        Btotal[0][2] += halfMag * (dr.x*dr.z * BlmBecl);
                        Btotal[1][1] += halfMag * (dr.y*dr.y * BlmBecl + Beclimbj);
                        Btotal[1][2] += halfMag * (dr.y*dr.z * BlmBecl);
                        Btotal[2][2] += halfMag * (dr.z*dr.z * BlmBecl + Beclimbj);
                    }
                } else  {
                    // Friction force
                    double fricStress = Fedge+(Fscrew-Fedge)*dangle;
                    FricForce += fricStress * bMag * mag;

                    const Mat33 lineProjector = outer(dr, dr);
                    const double sintheta2 = 1.0 - costheta2;
                    // Bound the glide-to-line drag ratio for the 3D matrix inverse.
                    const double minGlideMobility = 1e-12 / Bline;
                    if (sintheta2 <= eps) {
                        const double theta = stress_ratio(system, burg, segs[s].plane);
                        const double mobility = screw_mobility(theta, mag);
                        const double screwDrag = 1.0 / fmax(mobility, minGlideMobility);
                        const Mat33 transverse = Mat33().eye() - lineProjector;
                        Btotal += halfMag * (Bline * lineProjector + screwDrag * transverse);
                    } else {
                        Vec3 nr = cross(burg, dr).normalized();
                        const Vec3 mr = cross(nr, dr);
                        const double mobility = costheta2 > 0.0 ?
                            screw_mobility(stress_ratio(system, burg, nr), mag) : 0.0;
                        // Eq. 34 interpolates velocity, so interpolate mobilities before inversion.
                        const double glideMobility = mobility * costheta2 + edgeMobility * sintheta2;
                        const double glideDrag = 1.0 / fmax(glideMobility, minGlideMobility);
                        const double climbDrag = sqrt(Beclimb2 * sintheta2 + BscrewReference2 * costheta2);
                        
                        // Orthogonalize climb direction wrt junction line direction
                        // to avoid numerical issues with binary junction nodes
                        if (linejunc == 1) {
                            nr -= dot(nr, tjunc) * tjunc;
                            nr = nr.normalized();
                        }
                        Btotal += halfMag * (Bline * lineProjector + glideDrag * outer(mr, mr) +
                                            climbDrag * outer(nr, nr));
                    }
                }  // End non-[0 0 1] arm
            }  // End loop over arms

            Btotal[1][0] = Btotal[0][1];
            Btotal[2][0] = Btotal[0][2];
            Btotal[2][1] = Btotal[1][2];
            FricForce /= 2.0;

            if (numNonZeroLenSegs > 0) {
                Mat33 invDragMatrix = Btotal.inverse();
                
                Vec3 f = fi;
                if (FricForce > eps) {
                    double fmag = f.norm();
                    if (fmag > FricForce) {
                        f -= FricForce/fmag * f;
                    } else {
                        f = Vec3(0.0);
                    }
                }
                
                vi = invDragMatrix * f;
                if (vmax > 0.0) 
                    apply_velocity_cap(vmax, vscale, vi);
            }
        }
        
        return vi;
    }
    
    static constexpr const char* name = "MobilityBCCPo";
};

namespace MobilityType {
    typedef MobilityLocal<MobilityBCCPo> BCC_PO;
}

} // namespace ExaDiS

EXADIS_MOBILITY(MobilityBCCPo, BCC_PO)

#endif
