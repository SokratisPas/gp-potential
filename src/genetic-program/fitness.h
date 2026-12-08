#pragma once

#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <vector>

#include "treeClass.h"
#include "POSCARdata.h"
#include "xyz-parser.h"

// #include <omp.h>   (for OpenMP functions)

// -----------------------------------------------
double fitnessFun_2elements(
	const Tree& tree_W,
	const Tree& tree_Mo,
	double cutoffIn,
	double cutoffOut,
	const std::vector<Snapshot>& data,
	std::optional<int> dataSample,
	std::mt19937& rng,
	int rank,
	double sizePenaltyFactor,
	double energyLossWeight,
	double forceLossWeight,
	const double energyVariance,
	const double forceVariance
)
{
	if (data.empty() || (dataSample && *dataSample <= 0))
		throw std::runtime_error("Error: No data provided or invalid data sample size.");
	if (!std::isfinite(energyLossWeight) || energyLossWeight < 0.0)
		throw std::runtime_error("Energy loss weight must be finite and nonnegative.");
	if (!std::isfinite(forceLossWeight) || forceLossWeight < 0.0)
		throw std::runtime_error("Force loss weight must be finite and nonnegative.");
	if (!std::isfinite(energyVariance) || energyVariance <= 0.0)
		throw std::runtime_error("Energy variance must be finite and greater than zero.");
	if (!std::isfinite(forceVariance) || forceVariance <= 0.0)
		throw std::runtime_error("Force variance must be finite and greater than zero.");

	// (to remember: std::optional overloads the * operator, it's not a pointer)
	const std::size_t sampleCount = dataSample
		? std::min(static_cast<std::size_t>(*dataSample), data.size())
		: data.size();
	std::vector<std::size_t> snapshotIndices(data.size());
	std::iota(snapshotIndices.begin(), snapshotIndices.end(), 0);

	// decide how many snapshots to sample
	if (dataSample)
		std::shuffle(snapshotIndices.begin(), snapshotIndices.end(), rng);
	snapshotIndices.resize(sampleCount);

	double energyLossTotal = 0.0;
	double forceLossTotal = 0.0;
	std::exception_ptr evaluationError;

	// parallel region with openMP
	#pragma omp parallel reduction(+: energyLossTotal, forceLossTotal) shared(evaluationError)
	{
		#pragma omp for schedule(dynamic)
		for (std::size_t snapshotIndex = 0; snapshotIndex < snapshotIndices.size(); ++snapshotIndex)
		{
			try
			{
				const Snapshot& snapshot = data[snapshotIndices[snapshotIndex]];

				if (snapshot.numberOfAtoms < 1)
					throw std::runtime_error("Warning: Snapshot has no atoms.");

				// catch one atom snapshot
				// also maybe revisit this later
				if (snapshot.numberOfAtoms == 1)
					continue;

				double EsnapshotTotal = 0.0;
				std::vector<Vec3> predictedForces(snapshot.atoms.size());

				for (std::size_t atomIndex = 0; atomIndex < snapshot.atoms.size(); ++atomIndex)
				{
					const auto& atom = snapshot.atoms[atomIndex];
					// use tree based on the central atom type
					const Tree* atomTree = nullptr;
					if (atom.type == "W")
						atomTree = &tree_W;
					else if (atom.type == "Mo")
						atomTree = &tree_Mo;
					else
						throw std::runtime_error("Unsupported atom type: " + atom.type);

					std::vector<double> atomRadialDerivatives(atom.neighbors.size(), 0.0);
					for (std::size_t neighborIndex = 0; neighborIndex < atom.neighbors.size(); ++neighborIndex)
					{
						const Tree::EvaluationWithDerivatives evaluation =
							atomTree->evaluateWithDerivatives(
							neighborIndex,
							atom.neighbors,
							cutoffIn,
							cutoffOut
							);

						EsnapshotTotal += evaluation.energyValue;
						for (std::size_t i = 0; i < atomRadialDerivatives.size(); ++i)
							atomRadialDerivatives[i] += evaluation.neighborDistanceDerivatives[i];
					}

					for (std::size_t i = 0; i < atom.neighbors.size(); ++i)
					{
						const Neighbor& neighbor = atom.neighbors[i];
						if (neighbor.atomIndex >= predictedForces.size())
							throw std::runtime_error("Neighbor atom index is out of range.");
						if (neighbor.distance <= 0.0)
							throw std::runtime_error("Cannot calculate force for zero-distance atoms.");

						const double radialForceScale = atomRadialDerivatives[i] / neighbor.distance;
						predictedForces[atomIndex].x += radialForceScale * neighbor.displacement.x;
						predictedForces[atomIndex].y += radialForceScale * neighbor.displacement.y;
						predictedForces[atomIndex].z += radialForceScale * neighbor.displacement.z;
						predictedForces[neighbor.atomIndex].x -= radialForceScale * neighbor.displacement.x;
						predictedForces[neighbor.atomIndex].y -= radialForceScale * neighbor.displacement.y;
						predictedForces[neighbor.atomIndex].z -= radialForceScale * neighbor.displacement.z;
					}
				}

				// - we divede by Natoms, bcz energy - Natoms have a linear relationship 
				//   bigger snapshots would contribute bigger errors
				// - in the dataset we have the total energy of the snapshot
				//   so we also calculate the total energy as a "sum of all the energy of each atom"
				// - we calc an EAM type energy so each not a sum excactly like a pair potential
				// Energy loss = SUM{[(E_snapshot - E_target) / Natoms_snap]^2} / N_snapshots
				energyLossTotal +=
					((EsnapshotTotal - snapshot.energy) / static_cast<double>(snapshot.numberOfAtoms))*
					((EsnapshotTotal - snapshot.energy) / static_cast<double>(snapshot.numberOfAtoms));

				// force loss 
				// we also divide by Natoms (same reasons)
				// Force loss = SUM{Sum_xyz(f_i - f_itarget)^2 ) / (3 * Natoms_snap)} / N_snapshots
				double snapshotForceLoss = 0.0;
				for (std::size_t i = 0; i < snapshot.atoms.size(); ++i)
				{
					const double dx = predictedForces[i].x - snapshot.atoms[i].force.x;
					const double dy = predictedForces[i].y - snapshot.atoms[i].force.y;
					const double dz = predictedForces[i].z - snapshot.atoms[i].force.z;
					snapshotForceLoss += dx * dx + dy * dy + dz * dz;
				}
				snapshotForceLoss /= 3.0 * static_cast<double>(snapshot.atoms.size());
				if (!std::isfinite(snapshotForceLoss))
					snapshotForceLoss = std::numeric_limits<double>::infinity();
				forceLossTotal += snapshotForceLoss;
			}
			catch (...)
			{
				#pragma omp critical(fitness_evaluation_error_lock)
				{
					if (!evaluationError)
						evaluationError = std::current_exception();
				}
			}
		}
	}
	// end of parallel region
	// throw exception now from master thread
	if (evaluationError)
		std::rethrow_exception(evaluationError);

	// devide with N snapshots
	energyLossTotal /= static_cast<double>(sampleCount);
	forceLossTotal /= static_cast<double>(sampleCount);

	// calc size penalty
	const int totalSize = tree_W.Size() + tree_Mo.Size();
	// each island has different size penalty	
	double sizePenalty = totalSize * sizePenaltyFactor * (rank + 1);
	
	// Final loss = w_e * L_e / Var(energy) + w_f * L_f / Var(force) + SizePenalty
	const double weightedNormalized_EnergyLoss =
		energyLossWeight * (energyLossTotal / energyVariance);
	const double weightedNormalized_ForceLoss =
		forceLossWeight * (forceLossTotal / forceVariance);

	std::cout << "========================\n"
		<< "Rank: " << rank
		<< ", Energy Loss: " << weightedNormalized_EnergyLoss
		<< ", Force Loss: " << weightedNormalized_ForceLoss
		<< ", Size Penalty: " << sizePenalty
		<< std::endl;

	double fitnessTotal =
		(weightedNormalized_EnergyLoss + weightedNormalized_ForceLoss) 
		+ sizePenalty;

	return fitnessTotal;
}
