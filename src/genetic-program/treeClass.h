#pragma once

#include <memory>

#include "primitives.h"
#include "xyz-parser.h"


// --------------------------------------------------------
// Node class, each node has one (inv6, inv12) 
// or two children (example: div, plus)
class Node {
public:
	const Primitive* primitive = nullptr;	// primitive (function, var, const)

	double constant = 0.0;	// usefull only if primitive is constant

	std::vector<std::shared_ptr<Node>> children;

	// in "GeneticProgram::ReplaceInd" we use "std::find" 
	// so we need the == and != operators
	// so we define them for Individual, Tree, Node
	bool operator==(const Node& other) const;
	bool operator!=(const Node& other) const;
};

// --------------------------------------------------------
// struct for parents, children of each node
struct NodeLocation
{
	std::shared_ptr<Node> node;
	std::shared_ptr<Node> parent;
	size_t childIndex;
};

// --------------------------------------------------------
// Tree class
class Tree {
public:
	std::shared_ptr<Node> root;
	
	struct EvaluationWithDerivatives
	{
		// energy of the snapshot of a given individual
		double energyValue;

		// derivative of energy with respect to neighbors[i].distance
		std::vector<double> neighborDistanceDerivatives;
	};

	// we need == and != check explanation in Node
	bool operator==(const Tree& other) const;
	bool operator!=(const Tree& other) const;

	int Size() const;	
	int Depth() const;	
	Tree Clone() const;	
	std::vector<NodeLocation> CollectNodes() const;	
	double evaluate(double r) const;	
	double evaluate(
		double r,
		const std::vector<Neighbor>& neighbors,
		double r_in,
		double r_out
	) const;
	EvaluationWithDerivatives evaluateWithDerivatives(
		size_t rNeighborIndex,
		const std::vector<Neighbor>& neighbors,
		double r_in,
		double r_out
	) const;
	std::string convertToStr() const;	// return the tree as a string representation
	void convertToStrPart(const std::shared_ptr<Node>& node, std::string& out) const;	
	std::shared_ptr<Node> CloneNode(const std::shared_ptr<Node>& node) const;

private:
	double evaluateNode(
		const std::shared_ptr<Node>& node,
		double r,
		const std::vector<Neighbor>* neighbors,
		double r_in,
		double r_out
	) const;
	EvaluationWithDerivatives evaluateNodeWithDerivatives(
		const std::shared_ptr<Node>& node,
		size_t rNeighborIndex,
		const std::vector<Neighbor>& neighbors,
		double r_in,
		double r_out
	) const;
	std::string nodeTypeToString(NodeType type) const;
	int Size(const std::shared_ptr<Node>& node) const;	
	int Depth(const std::shared_ptr<Node>& node) const;	
	void CollectNodes(
		const std::shared_ptr<Node>& node,
		const std::shared_ptr<Node>& parent,
		size_t childIndex,
		std::vector<NodeLocation>& nodes
	) const;	
	double smoothingFunction(double r_in, double r_out, double r) const;
	double smoothingFunctionDerivative(double r_in, double r_out, double r) const;
};


// ==============================
bool Node::operator==(const Node& other) const
{
	if (primitive != other.primitive || constant != other.constant || children.size() != other.children.size())
		return false;

	for (size_t i = 0; i < children.size(); ++i)
	{
		if (!children[i] || !other.children[i])
		{
			if (children[i] != other.children[i])
				return false;
			continue;
		}

		if (*children[i] != *other.children[i])
			return false;
	}

	return true;
}

// ==============================
bool Node::operator!=(const Node& other) const
{
	return !(*this == other);
}

// ==============================
bool Tree::operator==(const Tree& other) const
{
	if (!root || !other.root)
		return root == other.root;

	return *root == *other.root;
}

// ==============================
bool Tree::operator!=(const Tree& other) const
{
	return !(*this == other);
}

// ==============================
int Tree::Size() const
{
	return Size(root);
}

// ==============================
int Tree::Depth() const
{
	return Depth(root);
}

// ==============================
Tree Tree::Clone() const
{
	Tree copy;
	copy.root = CloneNode(root);
	return copy;
}

//===============================
std::vector<NodeLocation> Tree::CollectNodes() const
{
	std::vector<NodeLocation> nodes;

	CollectNodes(root, nullptr, 0, nodes);

	return nodes;
}

// ==============================
double Tree::evaluate(double r) const
{
	return evaluateNode(root, r, nullptr, 0.0, 1.0);
}

// ==============================
double Tree::evaluate(
	double r,
	const std::vector<Neighbor>& neighbors,
	double r_in,
	double r_out
) const
{
	return evaluateNode(root, r, &neighbors, r_in, r_out);
}

// ==============================
Tree::EvaluationWithDerivatives Tree::evaluateWithDerivatives(
	size_t rNeighborIndex,
	const std::vector<Neighbor>& neighbors,
	double r_in,
	double r_out
) const
{
	if (rNeighborIndex >= neighbors.size())
		throw std::out_of_range("Neighbor index is out of range.");

	return evaluateNodeWithDerivatives(root, rNeighborIndex, neighbors, r_in, r_out);
}

// ==============================
void Tree::convertToStrPart(const std::shared_ptr<Node>& node, std::string& out) const
{
	// there is no node
	if (!node)
		return;

	// var or const
	switch (node->primitive->type)
	{
	case NodeType::Const:
		out += std::to_string(node->constant);
		return;

	case NodeType::Var:
		out += "r";
		return;

	default:
		break;
	}

	// function
	out += nodeTypeToString(node->primitive->type);
	out += "(";

	for (size_t i = 0; i < node->children.size(); ++i)
	{
		convertToStrPart(node->children[i], out);

		if (i != node->children.size() - 1)
			out += ", ";
	}

	out += ")";
}

// ==============================
std::string Tree::convertToStr() const
{
	std::string out;
	convertToStrPart(root, out);
	return out;
}

// ==============================
double Tree::evaluateNode(
	const std::shared_ptr<Node>& node,
	double r,
	const std::vector<Neighbor>* neighbors,
	double r_in,
	double r_out
) const
{
	if (!node)
		throw std::runtime_error("Null node.");
	
	// found terminal node (var or const)
	switch (node->primitive->type)
	{
	case NodeType::Const:
		return node->constant;

	case NodeType::Var:
		return r;

	default:
		break;
	}

	// default case: function node

	// sum opprerators
	if (node->primitive->type == NodeType::SUM_W ||
		node->primitive->type == NodeType::SUM_Mo)
	{
		if (!neighbors)
			throw std::runtime_error("Sum primitive requires neighborhood context.");
		if (node->children.size() != 1)
			throw std::runtime_error("Sum primitive must have exactly one child.");

		const std::string& summingOverNeighborType =
			node->primitive->type == NodeType::SUM_W ? "W" : "Mo";
		double sum = 0.0;
		for (const auto& neighbor : *neighbors)
		{
			if (neighbor.type == summingOverNeighborType)
				sum += evaluateNode(
					node->children[0],
					neighbor.distance,
					neighbors,
					r_in,
					r_out
				) * smoothingFunction(r_in, r_out, neighbor.distance);
		}
		return sum;
	}

	// all other function nodes
	std::vector<double> childValues;
	childValues.reserve(node->children.size());

	for (const auto& child : node->children)
	{
		childValues.push_back(evaluateNode(child, r, neighbors, r_in, r_out));
	}

	return node->primitive->function(childValues);
}

// ==============================
Tree::EvaluationWithDerivatives Tree::evaluateNodeWithDerivatives(
	const std::shared_ptr<Node>& node,
	size_t rNeighborIndex,
	const std::vector<Neighbor>& neighbors,
	double r_in,
	double r_out
) const
{
	if (!node || !node->primitive)
		throw std::runtime_error("Null node or primitive.");
	if (rNeighborIndex >= neighbors.size())
		throw std::out_of_range("Neighbor index is out of range.");

	const std::size_t variableCount = neighbors.size();
	const double r = neighbors[rNeighborIndex].distance;
	auto makeZeroDerivatives = [variableCount]()
	{
		return std::vector<double>(variableCount, 0.0);
	};

	switch (node->primitive->type)
	{
	case NodeType::Const:
		return { node->constant, makeZeroDerivatives() };
	case NodeType::Var:
	{
		auto derivatives = makeZeroDerivatives();
		derivatives[rNeighborIndex] = 1.0;
		return { r, std::move(derivatives) };
	}
	default:
		break;
	}

	// SUM case
	if (node->primitive->type == NodeType::SUM_W ||
		node->primitive->type == NodeType::SUM_Mo)
	{
		if (node->children.size() != 1)
			throw std::runtime_error("Sum primitive must have exactly one child.");

		const std::string& summingOverNeighborType =
			node->primitive->type == NodeType::SUM_W ? "W" : "Mo";
		double sum = 0.0;
		auto derivatives = makeZeroDerivatives();
		for (std::size_t i = 0; i < neighbors.size(); ++i)
		{
			if (neighbors[i].type != summingOverNeighborType)
				continue;

			const EvaluationWithDerivatives child =
				evaluateNodeWithDerivatives(node->children[0], i, neighbors, r_in, r_out);
			const double smoothing =
				smoothingFunction(r_in, r_out, neighbors[i].distance);
			const double smoothingDerivative =
				smoothingFunctionDerivative(r_in, r_out, neighbors[i].distance);
			sum += child.energyValue * smoothing;		// apply smoothing function!!
			for (std::size_t j = 0; j < variableCount; ++j)
				derivatives[j] += child.neighborDistanceDerivatives[j] * smoothing;
			derivatives[i] += child.energyValue * smoothingDerivative;
		}

		return { sum, std::move(derivatives) };
	}

	// other nodes case
	if (node->children.size() != 2)
		throw std::runtime_error("Arithmetic primitive must have exactly two children.");
	const EvaluationWithDerivatives left =
		evaluateNodeWithDerivatives(node->children[0], rNeighborIndex, neighbors, r_in, r_out);
	const EvaluationWithDerivatives right =
		evaluateNodeWithDerivatives(node->children[1], rNeighborIndex, neighbors, r_in, r_out);
	auto derivatives = makeZeroDerivatives();
	double value = 0.0;

	switch (node->primitive->type)
	{
	case NodeType::Add:
		value = left.energyValue + right.energyValue;
		for (std::size_t i = 0; i < variableCount; ++i)
			derivatives[i] = left.neighborDistanceDerivatives[i] + right.neighborDistanceDerivatives[i];
		break;
	case NodeType::Sub:
		value = left.energyValue - right.energyValue;
		for (std::size_t i = 0; i < variableCount; ++i)
			derivatives[i] = left.neighborDistanceDerivatives[i] - right.neighborDistanceDerivatives[i];
		break;
	case NodeType::Mul:
		value = left.energyValue * right.energyValue;
		for (std::size_t i = 0; i < variableCount; ++i)
			derivatives[i] =
				left.neighborDistanceDerivatives[i] * right.energyValue +
				left.energyValue * right.neighborDistanceDerivatives[i];
		break;
	case NodeType::Div:
		if (std::abs(right.energyValue) < 1e-6)
			return { std::numeric_limits<double>::infinity(), makeZeroDerivatives() };
		value = left.energyValue / right.energyValue;
		for (std::size_t i = 0; i < variableCount; ++i)
		{
			derivatives[i] =
				(left.neighborDistanceDerivatives[i] * right.energyValue -
					left.energyValue * right.neighborDistanceDerivatives[i]) /
				(right.energyValue * right.energyValue);
		}
		break;
	case NodeType::Pow:
		value = std::pow(left.energyValue, right.energyValue);
		if (left.energyValue > 0.0)
		{
			for (std::size_t i = 0; i < variableCount; ++i)
			{
				derivatives[i] =
					value * (right.neighborDistanceDerivatives[i] * std::log(left.energyValue) +
						right.energyValue * left.neighborDistanceDerivatives[i] / left.energyValue);
			}
		}
		else if (left.energyValue < 0.0 &&
			std::all_of(
				right.neighborDistanceDerivatives.begin(),
				right.neighborDistanceDerivatives.end(),
				[](double derivative) { return derivative == 0.0; }) &&
			std::trunc(right.energyValue) == right.energyValue)
		{
			const double baseDerivative =
				right.energyValue * std::pow(left.energyValue, right.energyValue - 1.0);
			for (std::size_t i = 0; i < variableCount; ++i)
				derivatives[i] = baseDerivative * left.neighborDistanceDerivatives[i];
		}
		else if (left.energyValue == 0.0 && right.energyValue > 0.0 &&
			std::all_of(
				right.neighborDistanceDerivatives.begin(),
				right.neighborDistanceDerivatives.end(),
				[](double derivative) { return derivative == 0.0; }))
		{
			const double baseDerivative = right.energyValue == 1.0
				? 1.0
				: (right.energyValue > 1.0 ? 0.0 : std::numeric_limits<double>::infinity());
			for (std::size_t i = 0; i < variableCount; ++i)
				derivatives[i] = baseDerivative * left.neighborDistanceDerivatives[i];
		}
		else
		{
			std::fill(derivatives.begin(), derivatives.end(), std::numeric_limits<double>::quiet_NaN());
		}
		break;
	default:
		throw std::runtime_error("Unsupported primitive in derivative evaluation.");
	}

	return { value, std::move(derivatives) };
}

// ==============================
std::string Tree::nodeTypeToString(NodeType type) const
{
	switch (type)
	{
	case NodeType::Add:   	return "Add";
	case NodeType::Sub:   	return "Sub";
	case NodeType::Mul:   	return "Mul";
	case NodeType::Div:   	return "Div";
	case NodeType::Var:   	return "r";
	case NodeType::Const: 	return "Const";
	case NodeType::Pow:   	return "Pow";
	case NodeType::SUM_W:   return "SUM_W";
	case NodeType::SUM_Mo: 	return "SUM_Mo";
	}

	return "Unknown";
}

// ==============================
int Tree::Size(const std::shared_ptr<Node>& node) const
{
	if (!node)
		return 0;

	int size = 1;

	for (const auto& child : node->children)
		size += Size(child);

	return size;
}

// ==============================
int Tree::Depth(const std::shared_ptr<Node>& node) const
{
	if (!node)
		return 0;

	int maxDepth = 0;

	for (const auto& child : node->children)
		maxDepth = std::max(maxDepth, Depth(child));

	return maxDepth + 1;
}

// ==============================
std::shared_ptr<Node> Tree::CloneNode(const std::shared_ptr<Node>& node) const
{
	if (!node)
		return nullptr;

	auto newNode = std::make_shared<Node>();

	newNode->primitive = node->primitive;
	newNode->constant = node->constant;

	for (const auto& child : node->children)
	{
		newNode->children.push_back(CloneNode(child));
	}

	return newNode;
}

// =============================
void Tree::CollectNodes(
	const std::shared_ptr<Node>& node,
	const std::shared_ptr<Node>& parent,
	size_t childIndex,
	std::vector<NodeLocation>& nodes
) const
{
	if (!node)
		return;

	nodes.push_back({ node, parent, childIndex });

	for (size_t i = 0; i < node->children.size(); ++i)
	{
		CollectNodes(node->children[i], node, i, nodes);
	}
}

// =============================
// smoothing function from:
// "Fast, accurate, and transferable many-body interatomic
// potentials by symbolic regression, Alberto Hernandez, 2019"
// f(r) = (2r^2 - 3r_in^2 + r_out^2) * [(r_out^2 - r^2)^2] / (r_out^2 - r_in^2)^3
double Tree::smoothingFunction(double r_in, double r_out, double r) const
{
	if (r <= r_in)
		return 1.0;
	if (r >= r_out)
		return 0.0;

	const double rSquared = r * r;
	const double rInSquared = r_in * r_in;
	const double rOutSquared = r_out * r_out;
	const double rangeSquared = rOutSquared - rInSquared;

	return (2 * rSquared - 3 * rInSquared + rOutSquared) *
		std::pow(rOutSquared - rSquared, 2) /
		std::pow(rangeSquared, 3);
}

// ==============================
double Tree::smoothingFunctionDerivative(double r_in, double r_out, double r) const
{
	if (r <= r_in || r >= r_out)
		return 0.0;

	const double rSquared = r * r;
	const double rInSquared = r_in * r_in;
	const double rOutSquared = r_out * r_out;
	const double rangeSquared = rOutSquared - rInSquared;

	return 12.0 * r * (rOutSquared - rSquared) * (rInSquared - rSquared) /
		std::pow(rangeSquared, 3);
}